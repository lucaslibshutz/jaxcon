import jax.numpy as jnp
import jaxsim.typing as jtp
import jaxsim.api as js
from jaxcon import PosturalGain, TaskGain, MomentumController
from typing import Optional

class Configuration():
    """
    Represents a configuration state for a simulation model.

    Attributes
    -----------
        joint_positions (list or ndarray): The joint positions extracted from the provided data.
        com_position (ndarray): The center of mass position calculated using the provided model and data.
        duration (float): The duration for which this configuration is valid.
        contact_state (int): Indicates the contact state (0 for both feet, 1 for left foot, 2 for right foot).
        foot_rect (jtp.Array): Dimensions of the contact area for the feet.
        ineq_constraints (tuple): Inequality constraints for the QP solver, if specified.

    Args
    ----
        model (js.model.JaxSimModel): The simulation model used to compute the center of mass position.
        data (js.data.JaxSimModelData): The data containing joint positions and other relevant information.
        duration (float): The duration for which this configuration is valid.
        contact_state (int): Indicates the contact state (0 for both feet, 1 for left foot, 2 for right foot).
        foot_rect (jtp.Array): Dimensions of the contact area for the feet.
        ineq_constraints_params (dict, optional): Parameters for inequality constraints. Defaults to None.
    """
    def __init__(
        self,
        state_config: dict,
        # desired_joints_config: jtp.Array,
        # desired_com: jtp.Array,
        duration: float,
        foot_rect: jtp.Array,
        ineq_constraints_params: Optional[dict] = None
    ):
        self.desired_joints = state_config['desired_joint_config']
        self.desired_com = state_config['desired_com']
        self.duration = duration
        self.contact_state = state_config['contact_state']
        self.foot_rect = foot_rect
        self.postural_gain = state_config['postural_gain']
        self.task_gain = state_config['task_gain']
        self.reg = 1e-2

        # Set inequality constraints if provided as a dictionary, otherwise use default values
        if ineq_constraints_params is not None:
            self.ineq_constraints = MomentumController.get_ineq_constraints(
                mu_s=ineq_constraints_params.get('mu_s', jnp.asarray(1 / 3)),
                mu_t=ineq_constraints_params.get('mu_t', jnp.asarray(1 / 75)),
                contact_area=foot_rect,
                fz_min=ineq_constraints_params.get('fz_min', jnp.asarray(10.0)),
            )
        else:
            self.ineq_constraints = MomentumController.get_ineq_constraints(
                mu_s=jnp.asarray(1 / 3),
                mu_t=jnp.asarray(1 / 75),
                contact_area=foot_rect,
                fz_min=jnp.asarray(5.0),
            )
        
        self.output_data = -1
    
    def set_prev_state_data(self, data_obj: js.data.JaxSimModelData):
        self.prev_data = data_obj
    
#TODO: need to add methods to set gains and things from configuration file
