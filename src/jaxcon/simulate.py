from jaxcon import MomentumController, PosturalTaskController, Configuration, WrenchQP
from jaxcon import PosturalGain, TaskGain
import jax.numpy as jnp
import jaxsim.api as js
import jax
from copy import deepcopy

class Simulation:
  def __init__(self, model: js.model.JaxSimModel):
    self.model = model

  def state_init(self, state_config: Configuration):
    """
    Initialize simulation parameters to be passed to either a batched or non-batched `simulate` function.
    """
    self.init_data = state_config.prev_data

    self.state_config = state_config
    self.pT = PosturalTaskController(self.model.dofs())

    pos_gain = PosturalGain(self.model.dofs())
    pos_gain.Kp = state_config.postural_gain['Kp']
    pos_gain.Kd = state_config.postural_gain['Kd']

    self.pT.set_gain(pos_gain)

    task_gain = TaskGain()
    task_gain.Kp_L = 1/10 * state_config.task_gain['Kp'][:3]
    task_gain.Kp_W = state_config.task_gain['Kp'][3:]
    task_gain.Kd_L = 2.0 * jnp.sqrt(state_config.task_gain['Kp'][:3])
    task_gain.Ki_W = state_config.task_gain['Ki'][3:]

    # Define gains
    self.mC = MomentumController(
      gain = task_gain,
      mass = js.model.total_mass(model=self.model),
      dp_com_des = jnp.zeros(3),
      ddp_com_des = jnp.zeros(3),
      H_angular_des = jnp.zeros(3)
    )

    self.foot_idxs = js.frame.names_to_idxs(model=self.model,frame_names=("l_sole","r_sole"))

  def simulate(self, time_arr):
    c_status = self.state_config.contact_state
    reg = self.state_config.reg
    
    def step_fn(carry, idx):
        d_prev = carry

        # Get required quantities to pass into controllers
        Jc2 = jnp.asarray(jnp.vstack(jax.vmap(lambda idx: js.frame.jacobian(model=self.model, data=d_prev, frame_index=idx))(self.foot_idxs)))
        Jc1 = js.frame.jacobian(model=self.model, data=d_prev, frame_index=self.foot_idxs[0])

        J_full_shape = Jc2.shape
        J_slice_m = c_status * Jc1.shape[0] + (1-c_status) * J_full_shape[0]
        J_slice_n = c_status * Jc1.shape[1] + (1-c_status) * J_full_shape[1]

        Jc = Jc2[:J_slice_m,:J_slice_n]
        
        wH2 = jnp.vstack(jax.vmap(lambda idx: js.frame.transform(model=self.model, data=d_prev, frame_index=idx))(self.foot_idxs))
        wH1 = js.frame.transform(model=self.model, data=d_prev, frame_index=self.foot_idxs[0])

        w_full_shape = wH2.shape
        w_slice_m = c_status * wH1.shape[0] + (1-c_status) * w_full_shape[0]
        w_slice_n = c_status * wH1.shape[1] + (1-c_status) * w_full_shape[1]

        w_H_frames = wH2[:w_slice_m,:w_slice_n]

        p_com = js.com.com_position(model=self.model, data=d_prev)
        des_com = self.state_config.desired_com + jnp.zeros(3).at[2].set(js.com.com_position(model=self.model,data=self.init_data)[2]) # account for Z offset
        H = js.com.centroidal_momentum(model=self.model, data=d_prev)
        M = js.model.free_floating_mass_matrix(model=self.model,data=d_prev)
        h = js.model.free_floating_bias_forces(model=self.model,data=d_prev)
        B = jnp.vstack([jnp.zeros([6,self.model.dofs()]),jnp.eye(self.model.dofs())])

        # Get equality constraints
        # get angular error term
        d2 = deepcopy(d_prev)
        joint_error = d_prev.joint_positions - self.state_config.desired_joints

        Jb = Jc[:,0:6]
        Js = Jc[:,6:]
        damp_reg = 1e-7
        Jb_pd = Jb.T @ jnp.linalg.inv(Jb @ Jb.T + damp_reg * jnp.eye(Jb.shape[0]))

        base_vel_tot = Jb_pd @ Js @ joint_error
        d2.replace(
           model = self.model,
           joint_velocities = joint_error,
           base_linear_velocity = base_vel_tot[:3],
           base_angular_velocity = base_vel_tot[3:]
        )

        H2_ang = js.com.centroidal_momentum(model=self.model,data=d2)[3:]

        Aeq, beq = self.mC.get_equality_constraints(H,p_com,des_com,w_H_frames,int_term=H2_ang)

        # Get initial torques and separated torques to use for QP and then for step function
        tau_0_model, tau_0_sigma = self.pT.get_postural_task_torque(
            s = d_prev.joint_positions - self.state_config.desired_joints,
            ds = d_prev.joint_velocities,
            M = M, 
            Jc = Jc,
            h = h,
            B = B 
        )

        tau_sigma, tau_model = self.mC.get_momentum_torques(
            M = M,
            h = h,
            B = B,
            Jc = Jc,
            tau_0_sigma=tau_0_sigma,
            tau_0_model=tau_0_model,
        )

        # Transform local inequality constraints to global left and right feet
        Adeq_local, bdeq_local = self.state_config.ineq_constraints


        Adeq_left_local, bdeq_left = self.mC.local_to_global(
            Adeq_local, bdeq_local, wH2[:4,:]
        )
        Adeq_right_local, bdeq_right = self.mC.local_to_global(
            Adeq_local, bdeq_local, wH2[4:,:]
        )

        Adeq_left = jnp.hstack([
            Adeq_left_local, jnp.zeros((Adeq_left_local.shape[0], 6))
        ])

        Adeq_right = jnp.hstack([
            jnp.zeros((Adeq_right_local.shape[0],6)), Adeq_right_local
        ])

        Adeq_full = jnp.vstack([Adeq_left, Adeq_right])
        bdeq_full = jnp.hstack([bdeq_left, bdeq_right])

        a_full_shape = Adeq_full.shape
        a_slice_m = c_status * Adeq_left_local.shape[0] + (1-c_status) * a_full_shape[0]
        a_slice_n = c_status * Adeq_left_local.shape[1] + (1-c_status) * a_full_shape[1]


        b_full_shape = bdeq_full.shape
        b_slice_m = c_status * Adeq_left_local.shape[0] + (1-c_status) * b_full_shape[0]

        Adeq = Adeq_full[:a_slice_m, :a_slice_n]
        bdeq = bdeq_full[:b_slice_m]


        # Define QP parameters and WrenchQP object to get force
        NullA = jnp.eye(Aeq.shape[1]) - jnp.linalg.pinv(Aeq) @ Aeq
        sigma_NA = tau_sigma @ NullA

        h_1 = Aeq.T @ Aeq + reg * jnp.eye(Aeq.shape[1])
        h_2 = (sigma_NA.T @ sigma_NA) + reg * jnp.eye(sigma_NA.shape[1])

        g_1 = -Aeq.T @ beq
        g_2 = (sigma_NA).T @ (tau_sigma @ jnp.linalg.pinv(Aeq) @ (beq) + tau_model)

        hessian = (1-c_status) * h_1 + c_status * h_2
        gradient = (1-c_status) * g_1 + c_status * g_2

        qp = WrenchQP(
            H = hessian,
            G = gradient,
            Aeq=Aeq,
            beq=beq,
            Adeq=Adeq,
            bdeq=bdeq,
        )

        f = qp.solve()

        tau = tau_sigma @ jnp.linalg.pinv(Aeq) @ beq + sigma_NA @ f + tau_model

        # Pass tau into js.model.step function
        d_next = js.model.step(model=self.model,data=d_prev,joint_force_references=tau)

        qpos = d_next.joint_positions
        pos = d_next.base_position
        quat = d_next.base_quaternion


        return d_next, (qpos, pos, quat)


    num_steps = len(time_arr)
    data_final, (q_hist, base_pos_list, base_quat_list) = jax.lax.scan(step_fn, self.init_data, jnp.arange(num_steps))
    return data_final, (q_hist, base_pos_list, base_quat_list)

