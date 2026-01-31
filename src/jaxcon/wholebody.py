import jax.numpy as jnp
# import jax_dataclasses as jdc
import jaxsim.typing as jtp
# from jaxsim.api.model import JaxSimModel
import jaxsim.math
from jaxopt import OSQP 
from jax import tree_util
from dataclasses import field, dataclass
import jax
from typing import Optional

@tree_util.register_pytree_node_class
@dataclass
class PosturalGain:
    """
    Represents the postural gain parameters for a robotic system.

    Attributes:
        ndof (jtp.Int): Number of degrees of freedom.
        Kp (jtp.Array): Proportional gain matrix.
        Kd (jtp.Array): Derivative gain matrix.
    """
    ndof: int | jtp.Int
    Kp: jtp.Array = field(init=False)
    Kd: jtp.Array = field(init=False)

    def __post_init__(self):
        """
        Initializes the proportional and derivative gain matrices to ones.
        """
        self.Kp = jnp.ones(self.ndof)
        self.Kd = jnp.ones(self.ndof)

    def tree_flatten(self):
        """
        Flattens the object into its constituent components for JAX tree operations.

        Returns:
            tuple: Flattened components and auxiliary data.
        """
        return (self.Kp, self.Kd), self.ndof

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """
        Reconstructs the object from its flattened components.

        Args:
            aux_data: Auxiliary data used during flattening.
            children: Flattened components.

        Returns:
            PosturalGain: Reconstructed object.
        """
        ndof = aux_data
        Kp, Kd = children
        obj = cls(ndof)
        object.__setattr__(obj, 'Kp',Kp)
        object.__setattr__(obj, 'Kd',Kd)
        return obj

@tree_util.register_pytree_node_class
@dataclass
class TaskGain:
    """
    Represents the task gain parameters for a robotic system.

    Attributes:
        Kp (jtp.Array): Proportional gain matrix for task control.
        Ki (jtp.Array): Integral gain matrix for task control.
    """
    Kp_L: jtp.Array = field(init=False)
    Kp_W: jtp.Array = field(init=False)
    Kd_L: jtp.Array = field(init=False)
    Ki_W: jtp.Array = field(init=False)

    def __post_init__(self):
        """
        Initializes the proportional and integral gain matrices to ones.
        """
        self.Kp_L = jnp.ones(3)
        self.Kp_W = jnp.ones(3)
        self.Kd_L = jnp.ones(3)
        self.Ki_W = jnp.ones(3)

    def tree_flatten(self):
        """
        Flattens the object into its constituent components for JAX tree operations.

        Returns:
            tuple: Flattened components and auxiliary data.
        """
        return (self.Kp_L, self.Kp_W, self.Kd_L, self.Ki_W), None

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        """
        Reconstructs the object from its flattened components.

        Args:
            aux_data: Auxiliary data used during flattening.
            children: Flattened components.

        Returns:
            TaskGain: Reconstructed object.
        """
        Kp_L, Kp_W, Kd_L, Ki_W = children
        obj = cls.__new__(cls)
        object.__setattr__(obj, 'Kp_L', Kp_L)
        object.__setattr__(obj, 'Kp_W', Kp_W)
        object.__setattr__(obj, 'Kd_L', Kd_L)
        object.__setattr__(obj, 'Ki_W', Ki_W)
        return obj

@tree_util.register_pytree_node_class
@dataclass
class PosturalTaskController:
    """
    Stateful controller for joint posture. Registered as a pytree.

    Attributes:
        ndof (jtp.Int): Number of degrees of freedom.
        gain (PosturalGain): Gain parameters for postural control.
        s_des (jtp.Array): Desired joint positions.
        ds_des (jtp.Array): Desired joint velocities.
    """
    def __init__(self, ndof: jtp.Int | int):
        self.ndof = ndof
        self.gain = PosturalGain(ndof)
        self.s_des = jnp.zeros(ndof)
        self.ds_des = jnp.zeros(ndof)

    def set_gain(self, gain: PosturalGain):
        """
        Sets the gain parameters for postural control.

        Args:
            gain (PosturalGain): Gain parameters.
        """
        self.gain = gain

    def set_desired_posture(self, s: jtp.Array, ds: jtp.Array):
        """
        Sets the desired joint positions and velocities.

        Args:
            s (jtp.Array): Desired joint positions.
            ds (jtp.Array): Desired joint velocities.
        """
        self.s_des = s
        self.ds_des = ds

    def get_postural_task_torque(
        self,
        s: jtp.Array,
        ds: jtp.Array,
        M: jtp.Array,
        Jc: jtp.Array,
        h: jtp.Array,
        B: jtp.Array,
    ) -> tuple[jtp.Array, jtp.Array]:
        """
        Computes the torque required for postural control.

        Args:
            s (jtp.Array): Current joint positions.
            ds (jtp.Array): Current joint velocities.
            M (jtp.Array): Mass matrix.
            Jc (jtp.Array): Jacobian matrix for constraints.
            h (jtp.Array): Nonlinear effects vector.
            B (jtp.Array): Selection matrix.

        Returns:
            tuple[jtp.Array, jtp.Array]: Model-based and sigma-based torques.
        """
        Mb = M[0:6,0:6]
        Mbs = M[0:6,6:]
        Ms = M[6:,6:]
 
        Mb_inv = jnp.linalg.inv(Mb)
        M_inv = jnp.linalg.inv(M)
        JM_inv = Jc @ M_inv
        # Lambda = JM_inv @ B
        Lambda = Jc[:,6:] @ jnp.linalg.inv(Ms)
        pinv_Lambda = jnp.linalg.pinv(Lambda)

        Mbar = Ms-jnp.transpose(Mbs) @ Mb_inv @ Mbs

        s_err = s - self.s_des
        ds_err = ds - self.ds_des

        NLambda = jnp.eye(Lambda.shape[1]) - pinv_Lambda @ Lambda # Null space projector
        u_0 = -jnp.diag(self.gain.Kp) @ NLambda @ (Mbar @ s_err) - jnp.diag(self.gain.Kd) @ NLambda @ (Mbar @ds_err)
        # u_0  = - self.gain.Kp @ s_err - self.gain.Kd @ ds_err

        tau_0_model = h[6:] - Mbs.T @ Mb_inv @ h[0:6] + u_0
        tau_0_sigma = - Jc[:,6:].T + Mbs.T @ Mb_inv @ Jc[:,0:6].T

        return tau_0_model, tau_0_sigma

    
    def tree_flatten(self):
        """
        Flattens the object into its constituent components for JAX tree operations.

        Returns:
            tuple: Flattened components and auxiliary data.
        """
        return (self.gain, self.s_des, self.ds_des), self.ndof

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """
        Reconstructs the object from its flattened components.

        Args:
            aux_data: Auxiliary data used during flattening.
            children: Flattened components.

        Returns:
            PosturalTaskController: Reconstructed object.
        """
        ndof = aux_data
        gain, s_des, ds_des = children
        obj = cls(ndof)
        object.__setattr__(obj, 'gain', gain)
        object.__setattr__(obj, 's_des', s_des)
        object.__setattr__(obj, 'ds_des', ds_des)
        return obj

@tree_util.register_pytree_node_class
@dataclass
class MomentumController:
    """
    Controller for momentum-based control of a robotic system.

    Attributes:
        gain (TaskGain): Gain parameters for momentum control.
        mass (jtp.Float): Mass of the system.
        dp_com_des (jtp.Array): Desired center of mass velocity.
        ddp_com_des (jtp.Array): Desired center of mass acceleration.
        H_angular_des (jtp.Array): Desired angular momentum.
    """
    gain: TaskGain
    mass: jtp.Float 
    dp_com_des: jtp.Array
    ddp_com_des: jtp.Array
    H_angular_des: jtp.Array

    def set_gain(self, gain: TaskGain):
        """
        Sets the gain parameters for momentum control.

        Args:
            gain (TaskGain): Gain parameters.
        """
        self.gain = gain

    def set_desired_traj(
        self,
        dp_com: jtp.Array,
        ddp_com: jtp.Array,
    ):
        """
        Sets the desired trajectory for the center of mass.

        Args:
            dp_com (jtp.Array): Desired center of mass velocity.
            ddp_com (jtp.Array): Desired center of mass acceleration.
        """
        self.dp_com_des = dp_com
        self.ddp_com_des = ddp_com

    def set_desired_angular_momentum(
        self,
        H_angular: jtp.Array,
    ):
        """
        Sets the desired angular momentum.

        Args:
            H_angular (jtp.Array): Desired angular momentum.
        """
        self.H_angular_des = H_angular

    def get_equality_constraints(
        self,
        H: jtp.Array,
        p_com: jtp.Array, # current center of mass position
        p_com_target: jtp.Array, # allow for time history of target trajectory
        w_H_frames: jtp.Array,
        int_term: Optional[jtp.Array] = jnp.zeros(3)
    ) -> tuple[jtp.Array, jtp.Array]:
        """
        Computes the equality constraints for momentum control.

        Args:
            H (jtp.Array): Current momentum.
            p_com (jtp.Array): Current center of mass position.
            p_com_target (jtp.Array): Target center of mass position.
            w_H_frames (jtp.Array): Transformation matrices for contact frames.

        Returns:
            tuple: Equality constraint matrices.
        """
        n_rows, _ = w_H_frames.shape
        n_contacts = n_rows // 4

        def compute_contact(Aeq, contact_idx):
            start_row = contact_idx * 4
            start_column = 0
            w_H_i = jax.lax.dynamic_slice(w_H_frames, (start_row,start_column),(4,4))
            r_i = w_H_i[0:3,3] - p_com
            S_r_i = jaxsim.math.Skew.wedge(r_i)

            G_X_i = jnp.block([
                [jnp.eye(3), jnp.zeros((3,3))],
                [S_r_i, jnp.eye(3)]
            ])

            start_row = 0
            start_column = contact_idx * 6
            Aeq = jax.lax.dynamic_update_slice(Aeq, G_X_i, (start_row,start_column))
            return Aeq, None
        
        Aeq = jnp.zeros([6, 6*n_contacts])
        Aeq, _ = jax.lax.scan(compute_contact,Aeq,jnp.arange(n_contacts))

        ddp_com_star = self.ddp_com_des - jnp.diag(self.gain.Kp_L) @ (p_com - p_com_target) - jnp.diag(self.gain.Kd_L) @ (H[:3] / self.mass - self.dp_com_des)

        dH_ang_star = -jnp.diag(self.gain.Kp_W) @ H[3:] - jnp.diag(self.gain.Ki_W) @ int_term

        dH_star = jnp.concatenate([self.mass * ddp_com_star, dH_ang_star])

        f_grav = jnp.zeros(6).at[2].set(-self.mass * 9.81)
        beq = dH_star - f_grav

        return (Aeq, beq)

    @staticmethod
    def get_ineq_constraints(
        mu_s: jtp.Float,
        mu_t: jtp.Float,
        contact_area: jtp.Array,
        fz_min: jtp.Float
    ):
        """
        Computes the inequality constraints for momentum control.

        Args:
            mu_s (jtp.Float): Static friction coefficient.
            mu_t (jtp.Float): Torsional friction coefficient.
            contact_area (jtp.Array): Contact area dimensions.
            fz_min (jtp.Float): Minimum normal force.

        Returns:
            list: Inequality constraint matrices.
        """
        A1 = jnp.array([[0, 0,  contact_area[0,0],  0,  1, 0],
                       [0, 0, -contact_area[0,1],  0, -1, 0],
                       [0, 0,  contact_area[1,0], -1,  0, 0],
                       [0, 0, -contact_area[1,1],  1,  1, 0]])
        b1 = jnp.zeros(4)

        # Torsional Friction
        A2 = jnp.array([[0, 0, -mu_t, 0, 0,  1],
                       [0, 0, -mu_t, 0, 0, -1]])
        b2 = jnp.zeros(2)

        # Unilateral Contact
        A3 = jnp.array([[0, 0, -1, 0, 0,  0]])
        b3 = jnp.array([-fz_min])

        # Friction Cone
        A4 = jnp.array([[ 1,  0, -mu_s,  0,  0, 0],
                       [-1,  0, -mu_s,  0,  0, 0],
                       [ 0,  1, -mu_s,  0,  0, 0],
                       [ 0, -1, -mu_s,  0,  0, 0]])
        b4 = jnp.zeros(4)


        Adeq = jnp.block([[A1], [A2], [A3], [A4] ]) 
        bdeq = jnp.concatenate((b1, b2, b3, b4)) 
        
        return [Adeq, bdeq]

    @staticmethod
    def local_to_global(
        A_local: jtp.Array,
        b_local: jtp.Array,
        w_H: jtp.Array,
    ) -> tuple[jtp.Array, jtp.Array]:
        """
        Transforms local inequality constraints to global frame constraints.

        Args:
            A_local (jtp.Array): Local inequality constraint matrix.
            b_local (jtp.Array): Local inequality constraint vector.
            w_H (jtp.Array): Transformation matrix.

        Returns:
            tuple: Global inequality constraint matrices.
        """
        w_R_i = w_H[:3,:3]
        ii_X_iw = jnp.block([
            [w_R_i.T, jnp.zeros((3,3))],
            [jnp.zeros((3,3)), w_R_i.T],
        ])
        A_global = A_local @ ii_X_iw
        return A_global, b_local
    
    def get_momentum_torques(
        self,
        # gain: MGain,
        M: jtp.Array,
        h: jtp.Array,
        B: jtp.Array,
        Jc: jtp.Array,
        tau_0_sigma: jtp.Array,
        tau_0_model: jtp.Array,
    ) -> tuple[jtp.Array, jtp.Array]:
        """
        Computes the torques required for momentum control.

        Args:
            M (jtp.Array): Mass matrix.
            h (jtp.Array): Nonlinear effects vector.
            B (jtp.Array): Selection matrix.
            Jc (jtp.Array): Jacobian matrix for constraints.
            tau_0_sigma (jtp.Array): Sigma-based torque.
            tau_0_model (jtp.Array): Model-based torque.

        Returns:
            tuple: Sigma-based and model-based torques.
        """
        M_inv = jnp.linalg.inv(M)
        JM_inv = Jc @ M_inv
        Lambda = JM_inv @ B
        pinv_Lambda = jnp.linalg.pinv(Lambda)
        NLambda = jnp.eye(Lambda.shape[1]) - pinv_Lambda @ Lambda # Null space projector

        # tau_sigma = -(pinv_Lambda @ Jc @ M_inv @ Jc.T + NLambda @ tau_0_sigma)
        # tau_model = pinv_Lambda @ (Jc @ M_inv @ h) + NLambda @ tau_0_model # Jdot nu term omitted here for simplicity, can add later
        tau_sigma = -pinv_Lambda @ JM_inv @ Jc.T + NLambda @ tau_0_sigma
        tau_model = pinv_Lambda @ (JM_inv @ h) + NLambda @ tau_0_model

        return tau_sigma, tau_model


    def tree_flatten(self):
        """
        Flattens the object into its constituent components for JAX tree operations.

        Returns:
            tuple: Flattened components and auxiliary data.
        """
        children = (
            self.gain,
            self.mass,
            self.dp_com_des,
            self.ddp_com_des,
            self.H_angular_des
        )
        aux = None
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux_data ,children):
        """
        Reconstructs the object from its flattened components.

        Args:
            aux_data: Auxiliary data used during flattening.
            children: Flattened components.

        Returns:
            MomentumController: Reconstructed object.
        """
        gain, mass, dp_com_des, ddp_com_des, H_ang_des = children
        obj = cls.__new__(cls)
        object.__setattr__(obj,'gain',gain)
        object.__setattr__(obj,'mass',mass)
        object.__setattr__(obj,'dp_com_des',dp_com_des)
        object.__setattr__(obj,'ddp_com_des',ddp_com_des)
        object.__setattr__(obj,'H_angular_des',H_ang_des)
        return obj

@tree_util.register_pytree_node_class
@dataclass
class WrenchQP:
    """
    Quadratic programming solver for wrench optimization.

    Attributes:
        H (jtp.Array): Quadratic cost matrix.
        G (jtp.Array): Linear cost vector.
        Aeq (jtp.Array): Equality constraint matrix.
        beq (jtp.Array): Equality constraint vector.
        Adeq (jtp.Array): Inequality constraint matrix.
        bdeq (jtp.Array): Inequality constraint vector.
    """
    H: jtp.Array
    G: jtp.Array
    Aeq: jtp.Array
    beq: jtp.Array
    Adeq: jtp.Array
    bdeq: jtp.Array

    def solve(self):
        """
        Solves the quadratic programming problem using OSQP.

        Returns:
            jtp.Array: Primal solution vector.
        """
        qp = OSQP()
        result = qp.run(
            params_obj=(self.H, self.G),
            params_eq = (self.Aeq, self.beq),
            params_ineq = (self.Adeq, self.bdeq)
        )
        return jnp.asarray(result.params.primal)

    def tree_flatten(self):
        """
        Flattens the object into its constituent components for JAX tree operations.

        Returns:
            tuple: Flattened components and auxiliary data.
        """
        children = (self.H, self.G, self.Aeq, self.beq, self.Adeq, self.bdeq)
        aux_data = None
        return children, aux_data

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        """
        Reconstructs the object from its flattened components.

        Args:
            aux_data: Auxiliary data used during flattening.
            children: Flattened components.

        Returns:
            WrenchQP: Reconstructed object.
        """
        H, G, Aeq, beq, Adeq, bdeq = children
        obj = cls.__new__(cls)
        object.__setattr__(obj, 'H', H)
        object.__setattr__(obj, 'G', G)
        object.__setattr__(obj, 'Aeq', Aeq)
        object.__setattr__(obj, 'beq', beq)
        object.__setattr__(obj, 'Adeq', Adeq)
        object.__setattr__(obj, 'bdeq', bdeq)
        return obj
