# JAXCon Examples

This folder contains example `python` scripts that demonstrate how to use JAXCon for controlling the [ergoCub](https://ergocub.eu/), whose repository is linked [here](https://github.com/ami-iit/ergocub-software).

## Example Scripts
| Python Script | Description |
| :-: | :---------- |
| [`ergoCub_example.py`](./ergoCub_example.py) | A simple script that runs a single test on the ergoCub robot. It demonstrates how to set up the JAXCon environment and run a basic test on a single robot, where it balances on two feet, while also exporting a simulation using [`JAXSim`](https://github.com/ami-it/jaxsim). |
| [`oscillation_example.py`](./oscillation_example.py) | A more complex version of `ergoCub_example.py` that shows how to test the effects of a lateral center of mass oscillation on the robot, while also running in a specified batch size with [`JAX`](https://github.com/jax-ml/jax). |
| [`sigmoid_example.py`](./sigmoid_example.py) | An alteration of `oscillation_example.py` that demonstrates how to position the center of mass of the robot on one of its feet. |
| [`iCub_yoga.py`](./iCub_yoga.py) | An example script that shows how to load a pre-defined state configuration for a specified robot, and how to use the `StateMachine` API to allow a robot to perform complex movements. |
## How to run the examples

First ensure that either your `conda` or `pixi` environment is activated by running the following:

##### For `conda`:

```python
conda activate jaxcon
```

##### For `pixi`:
```python
pixi shell
```

**To run on GPU** (*only on Linux*):
```python
pixi shell -e gpu
```

Then, ensure that the proper environment variables are set, either with OS or the method of your choice:

- `"MUJOCO_GL"`: set to `egl` for Linux or Windows, or `glfw` for macOS.
- `"XLA_PYTHON_CLIENT_PREALLOCATE"`: set to `false` to avoid preallocating memory, which can cause slowdowns when running on GPU. This does not affect performance while running on CPU.
- `"JAX_PLATFORM_NAME"`: set to `cpu` if you are testing a script on CPU while in the GPU environment, otherwise `JAX` will default to the environment's available device.


