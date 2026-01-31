# import os
import jax
import jaxcon
import jaxsim.mujoco
import jaxsim.api as js
import robot_descriptions.ergocub_description
import pathlib
import jax.numpy as jnp
from colorama import Style, Fore
from tqdm import tqdm
import time

END = 8.0
BATCH_SIZE = 4
FPS = 80
FINAL_OFFSET = 0.0625 # final offset size
ALPHA = 0.4 # for steepness of sigmoid function offset

jax.config.update("jax_debug_nans",True)

print(Style.BRIGHT + Fore.RED + "Sigmoid Test" + Style.RESET_ALL)
print(Style.BRIGHT + Fore.CYAN + f"Offset: {FINAL_OFFSET}" + Style.RESET_ALL)
print(Style.BRIGHT + Fore.CYAN + f"Alpha: {ALPHA}" + Style.RESET_ALL)
print(Style.BRIGHT + Fore.CYAN + f"Simulation Length: {END} s" + Style.RESET_ALL)
print(Style.BRIGHT + Fore.CYAN + f"Batch Size: {BATCH_SIZE}" + Style.RESET_ALL)
# Initialize model and initial data
model_path = pathlib.Path(
    robot_descriptions.ergocub_description.URDF_PATH.replace(
        "ergoCubSN002","ergoCubSN001"
    )
)

# model_path = pathlib.Path("model.urdf").read_text()

model_old = js.model.JaxSimModel.build_from_model_description(
     model_path, time_step = 1e-3,
)
joints_list = tuple(('l_shoulder_pitch', 'l_shoulder_roll', 'l_shoulder_yaw', 'l_elbow',
               'r_shoulder_pitch', 'r_shoulder_roll', 'r_shoulder_yaw', 'r_elbow', 
               'l_hip_pitch', 'l_hip_roll', 'l_hip_yaw', 'l_knee', 'l_ankle_pitch', 'l_ankle_roll',
               'r_hip_pitch', 'r_hip_roll', 'r_hip_yaw', 'r_knee', 'r_ankle_pitch', 'r_ankle_roll'))

model = js.model.reduce(model=model_old, considered_joints = joints_list)

model_mass = js.model.total_mass(model=model)

row_length = int(jnp.sqrt(BATCH_SIZE))
row_dist = 0.3 * row_length

x,y = jnp.meshgrid(
  jnp.linspace(-row_dist, row_dist, row_length),
  jnp.linspace(-row_dist, row_dist, row_length),
)

xyz_coords = jnp.stack([
 x.flatten(),
 y.flatten(),
 0.80 * jnp.ones(BATCH_SIZE)
],axis=1)

data0_B = jax.vmap(
  lambda pos: js.data.JaxSimModelData.build(
    model = model,
    base_position = pos,
  )
)(xyz_coords)

t_arr = jnp.arange(0.0, END, model.time_step)
# Define gains
dofs = jnp.asarray(model.dofs())

pG = jaxcon.PosturalGain(dofs)
tG = jaxcon.TaskGain()

pT = jaxcon.PosturalTaskController(dofs)
mC = jaxcon.MomentumController(
    gain = tG,
    mass = model_mass,
    dp_com_des = jnp.zeros(3),
    ddp_com_des = jnp.zeros(3),
    H_angular_des = jnp.zeros(3),
)

foot_idxs = js.frame.names_to_idxs(model=model,frame_names=("l_sole","r_sole"))

# Inequality constraints for any part of simulation (mapping is the only part that is time dependent)
ineq_constraints = mC.get_ineq_constraints(
    mu_s=jnp.asarray(1/3),
    mu_t=jnp.asarray(1/75),
    contact_area=jnp.array([[-0.12, 0.12], [-0.05, 0.05]]),  # ergoCub foot size (x_min, x_max), (y_min,y_max)
    fz_min=jnp.asarray(10.0)
)

tau = jnp.zeros(model.dofs())


# Define simulate step function to be JIT compatible
@jax.jit
def simulate(model, d0, time_arr, foot_idxs, mC, pT, ineq_constraints):
    def step_fn(carry, sig):
        d_prev = carry

        # Get required quantities to pass into controllers
        Jc = jnp.vstack(jax.vmap(lambda idx: js.frame.jacobian(model=model,data=d_prev,frame_index=idx))(foot_idxs))
        # dJc = jnp.vstack(jax.vmap(lambda idx: js.frame.jacobian_derivative(model=model,data=data,frame_index=idx))(foot_idxs))
        p_com = js.com.com_position(model=model, data=d_prev)
        p_com_orig = js.com.com_position(model=model, data=d0)
        w_H_frames = jnp.vstack(jax.vmap(lambda idx: js.frame.transform(model=model,data=d_prev,frame_index=idx))(foot_idxs))
        H = js.com.centroidal_momentum(model=model, data=d_prev)
        M = js.model.free_floating_mass_matrix(model=model,data=d_prev)
        h = js.model.free_floating_bias_forces(model=model,data=d_prev)
        B = jnp.vstack([jnp.zeros([6,model.dofs()]),jnp.eye(model.dofs())])

        base_pos_des = p_com_orig + sig
        # Get equality constraints
        Aeq, beq = mC.get_equality_constraints(H,p_com,base_pos_des,w_H_frames)

        # Get initial torques and separated torques to use for QP and then for step function
        tau_0_model, tau_0_sigma = pT.get_postural_task_torque(
            s = d_prev.joint_positions,
            ds = d_prev.joint_velocities,
            M = M, 
            Jc = Jc,
            h = h,
            B = B 
        )

        tau_sigma, tau_model = mC.get_momentum_torques(
            M = M,
            h = h,
            B = B,
            Jc = Jc,
            tau_0_sigma=tau_0_sigma,
            tau_0_model=tau_0_model,
        )

        # Transform local inequality constraints to global left and right feet
        Adeq_local, bdeq_local = ineq_constraints

        Adeq_left_local, bdeq_left_local = mC.local_to_global(
            Adeq_local, bdeq_local, w_H_frames[:4,:]
        )
        Adeq_right_local, bdeq_right_local = mC.local_to_global(
            Adeq_local, bdeq_local, w_H_frames[4:,:]
        )

        Adeq_left = jnp.hstack([
            Adeq_left_local, jnp.zeros((Adeq_left_local.shape[0], 6))
        ])

        Adeq_right = jnp.hstack([
            jnp.zeros((Adeq_right_local.shape[0],6)), Adeq_right_local
        ])

        Adeq = jnp.vstack([Adeq_left,Adeq_right])
        bdeq = jnp.hstack([bdeq_left_local,bdeq_right_local])

        # Define QP parameters and WrenchQP object to get force
        reg = 1e-2
        NullA = jnp.eye(Aeq.shape[1]) - jnp.linalg.pinv(Aeq) @ Aeq
        sigma_NA = tau_sigma @ NullA

        hessian = (sigma_NA.T @ sigma_NA) + reg * jnp.eye(sigma_NA.shape[1])
        gradient = (sigma_NA).T @ (tau_sigma @ jnp.linalg.pinv(Aeq) @ (beq) + tau_model)

        qp = jaxcon.WrenchQP(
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
        d_next = js.model.step(model=model,data=d_prev,joint_force_references=tau)

        qpos = d_next.joint_positions
        pos = d_next.base_position
        quat = d_next.base_quaternion

        # Log wrenches in Z from output of QP
        fL_z = f[2]
        fR_z = f[8]

        return d_next, (qpos, pos, quat, fL_z, fR_z)

    k = 1.0

    t0 = time_arr[0] + ALPHA * (time_arr[-1] - time_arr[0])

    sigmoid_arr = FINAL_OFFSET * jax.nn.sigmoid(k * (time_arr - t0))

    data_final, (q_hist, base_pos_list, base_quat_list, l_hist, r_hist) = jax.lax.scan(step_fn, d0, sigmoid_arr)
    return (q_hist, base_pos_list, base_quat_list, l_hist, r_hist)


@jax.jit
def simulate_batch(model,data0_B, time_arr, foot_idxs, mC, pT, ineq_constraints):
    return jax.vmap(simulate, in_axes=(None,0,None, None, None, None, None))(
        model, data0_B, time_arr, foot_idxs, mC, pT, ineq_constraints
    )

print(Style.BRIGHT + Fore.YELLOW + "Compiling simulation..." + Style.RESET_ALL)
t0 = time.time()
comp_sim = jax.jit(simulate_batch).lower(model,data0_B,t_arr, foot_idxs, mC, pT, ineq_constraints).compile()
print(Style.BRIGHT + Fore.GREEN + "Compile time:", str(time.time() - t0) + Style.RESET_ALL)


# Run simulation
print(Style.BRIGHT + Fore.YELLOW + "Running simulation..." + Style.RESET_ALL)
t0 = time.time()
(q_hist, base_posList, base_quatList, lz_hist, rz_hist) = comp_sim(model,data0_B,t_arr, foot_idxs, mC, pT, ineq_constraints)
q_hist = q_hist.block_until_ready()
print(Style.BRIGHT + "Simulation Time: ", str(time.time() - t0) + Style.RESET_ALL)

# Simulate in mujoco
mjcf_string, assets = jaxsim.mujoco.ModelToMjcf.convert(
        model = model.built_from, #type: ignore
        cameras = jaxsim.mujoco.loaders.MujocoCamera.build_from_target_view(
            camera_name = "robot_camera",
            lookat = [0,0,0.75],
            distance = 5,
            azimuth = 150,
            elevation=-10,
        ),
)
helper_list = []
for idx in range(BATCH_SIZE):
    cur_helper = jaxsim.mujoco.MujocoModelHelper.build_from_xml(
        mjcf_description = mjcf_string, assets=assets
    )
    cur_helper.set_base_position(position=xyz_coords[idx]) #type: ignore
    helper_list.append(cur_helper)

recorder = jaxsim.mujoco.MujocoVideoRecorder(
    model = helper_list[0].model,
    data = [helper.data for helper in helper_list],
    fps = FPS,
    width = 1920,
    height = 1080,
)

t0 = time.time()
print(Style.BRIGHT + Fore.YELLOW + "Combining frames..." + Style.RESET_ALL)

n_frames = int(END * FPS)
frame_ts = jnp.linspace(0.0, END, n_frames, endpoint=False)

frame_idx = jnp.round(frame_ts / model.time_step).astype(int)
frame_idx = jnp.clip(frame_idx, 0, len(t_arr)-1)

for i in tqdm(frame_idx):
    for j, helper in enumerate(helper_list):
        helper.set_joint_positions(
            positions = q_hist[j,i,:], joint_names = model.joint_names()
        )
        helper.set_base_position(position=base_posList[j,i,:])
        helper.set_base_orientation(orientation=base_quatList[j,i,:])
    recorder.record_frame(camera_name="robot_camera")

print(Style.BRIGHT + Fore.GREEN + "Video recording finished." + Style.RESET_ALL)

# Generate file path, folder if it doesn't exist

script_path = pathlib.Path(__file__).resolve()
repo_root = script_path.parent.parent

vids_dir = repo_root / '.vids'

vids_dir.mkdir(parents=True,exist_ok=True)

output_video = vids_dir / 'sigmoid_example.mp4'
import mediapy as media
print(Style.BRIGHT + Fore.YELLOW + "Writing video..."  + Style.RESET_ALL)
media.write_video(output_video,recorder.frames,fps=recorder.fps)

from matplotlib import pyplot as plt
plt.figure()
plt.plot(lz_hist[0,:],label='left')
plt.plot(rz_hist[0,:],label='right')
plt.grid()
plt.xlabel('Time step')
plt.ylabel('Force magnitude')
plt.title(f"Offset: {FINAL_OFFSET}, Threshold Val: {min(lz_hist[0,-1],rz_hist[0,-1])}")
plt.legend()

plots_dir = repo_root / '.plots'
plots_dir.mkdir(parents=True,exist_ok=True)

ouptut_plot = plots_dir / 'force_history.png'

plt.savefig(ouptut_plot, dpi=300)
plt.close()
