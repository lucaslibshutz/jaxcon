import jax.numpy as jnp
import jaxsim.typing as jtp
import jaxsim.api as js
import jax
from jaxcon import PosturalGain, TaskGain, MomentumController, Configuration
from jaxcon import Simulation
from typing import Optional
from colorama import Style, Fore
import time

class StateMachine():
    """
    A class representing a state machine for managing sequential configurations and transitions.
    The StateMachine class is designed to handle a series of states, each associated with a specific configuration.
    It supports adding configurations, updating states based on time, and retrieving the current state with optional
    parameterized computations. The state machine can be configured to repeat its states or stop after reaching the
    last state.

    Attributes
    ----------
        data0 (js.data.JaxSimModelData): The initial data to be passed to the `jaxcon.api.simulate` function.
        configurations (dict): A dictionary mapping state identifiers to their corresponding configurations.
        time (float): The current time in the state machine.
        state_start_time (float): The time when the current state started.
        current_state (int): The identifier of the current state.

    Methods
    -------
        add_configuration(configuration: Configuration, state: int)
        set_states_from_dict(config_dict: dict, end_state: int)
        compute_offset(ref: float) -> float
        update(time: float) -> bool:
            Updates the state machine based on the current time and handles state transitions.
        get_state(use_parameterized=False, ref=0, pos=0, J=0, period=0.001, tracking_gain=0.01):
    """
    def __init__(self, model: js.model.JaxSimModel, data0: js.data.JaxSimModelData):
        self.data0 = data0
        self.configurations = {}
        self.time = 0
        self.state_start_time = -1
        self.current_state = 1
        # Define simulation object
        self.simObj = Simulation(model)
 
    def add_configuration(self, configuration: Configuration, state: int):
        """
        Adds a new configuration (state) to the state machine.

        Args
        ----
            configuration (Configuration): The configuration object to add to the state machine.
        """
        self.configurations[state] = configuration
    
    def set_states_from_dict(self, config_dict: dict, end_state: int):
        """
        Updates the state machine's configurations using a subset of states from the provided dictionary.

        Args
        ----
            config_dict (dict): A dictionary containing state configurations where keys represent state identifiers
                    and values represent their corresponding configurations. 
                    The items of the dict must be `jaxcon.Configuration` objects.
            end_state (int): The number of states to include from the dictionary. Only states up to this index
                     (exclusive) will be added to the configurations.

        Returns
        -------
            None: This method modifies the `configurations` attribute in place.

       """
        for state in list(config_dict.keys())[:end_state]:
            self.configurations[state] = config_dict[state]
    
    def update_state(self) -> bool:
        """
        Updates the state machine by incrementing the current state.

        Returns
        -------
            bool: True if the state machine is active, False if it has completed all states.
        """
        self.current_state += 1
        print(Style.BRIGHT + Fore.CYAN + "Changing to State " + str(self.current_state) + Style.RESET_ALL)

        if not self.configurations or self.current_state > max(self.configurations.keys()):
            self.current_state = max(self.configurations.keys()) if self.configurations else self.current_state
            return False

        return True
    
    def get_current_state_data(self, model):
        """
        Retrieves the current state with optional parameters for additional computations.

        Args
        ----
        """

        current_config = self.configurations[self.current_state]
        assert current_config is not None, "ERROR: current state is empty."
        assert current_config.prev_data is not None, "ERROR: previous state data is empty."



        print(Style.BRIGHT + Fore.YELLOW + f"Compiling State Simulation for State {self.current_state}..." + Style.RESET_ALL)
        t0 = time.time()
        time_arr = jnp.arange(self.state_start_time, self.state_start_time + current_config.duration, model.time_step)
        self.simObj.state_init(current_config)
        #TODO: need to add ability to insert smoothing times
        compiled_function = jax.jit(self.simObj.simulate).lower(time_arr).compile()
        print(Style.BRIGHT + Fore.GREEN + f"Compilation took {time.time() - t0:.2f} seconds." + Style.RESET_ALL)
        print(Style.BRIGHT + Fore.YELLOW + f"Running State Simulation for state {self.current_state}..." + Style.RESET_ALL)
        t0 = time.time()
        output_data, (q_state_hist, base_pos_hist, base_ori_hist) = compiled_function(time_arr)
        q_state_hist = q_state_hist.block_until_ready()
        print(Style.BRIGHT + Fore.GREEN + f"Simulation took {time.time() - t0:.2f} seconds." + Style.RESET_ALL)

        if self.current_state + 1 in self.configurations:  
            self.configurations[self.current_state + 1].set_prev_data(output_data)
        else:  
            print(Style.BRIGHT + Fore.RED + f"WARNING: State {self.current_state + 1} does not exist in configurations. Skipping prev_data assignment." + Style.RESET_ALL)

        self.update_state()

        return (q_state_hist, base_pos_hist, base_ori_hist)
