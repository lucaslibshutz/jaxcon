# import os
import jaxcon
import jaxsim.mujoco
import jax.numpy as jnp
import robot_configs.iCub_configuration as iCub_config
import jaxsim.api as js
from colorama import Style, Fore
import pathlib
from tqdm import tqdm
import jax

jax.config.update("jax_debug_nans",True)

model_old = js.model.JaxSimModel.build_from_model_description(
    iCub_config.urdf_path, time_step = 1e-3
)

model = js.model.reduce(model=model_old, considered_joints = iCub_config.joints_list)

joint_mask = jnp.array(
  [iCub_config.joints_list.index(joint) for joint in model.joint_names()],
  dtype = jnp.int32
)

init_jointPos = jnp.array([0.0,0.0,0.0,
                        -30.0,30.0,0.0,45.0,
                        -30.0,30.0,0.0,45.0,
                         0.0,0.0,0.0,0.0,0.0,0.0, 
                         0.0,0.0,0.0,0.0,0.0,0.0])*jnp.pi/180 # (in order of whole-body-controllers config of iCub)

good_init = init_jointPos[joint_mask]

data0 = js.data.JaxSimModelData.build(
    model = model,
    base_position = jnp.zeros(3).at[2].set(0.62),
    joint_positions = good_init,
)

sM = jaxcon.StateMachine(
    model = model,
    data0 = data0,
)

conf1 = jaxcon.Configuration(
    state_config = iCub_config.state_configs[1],
    duration = 4.0,
    foot_rect = iCub_config.foot_dimensions
)
conf1.set_prev_state_data(data0)
conf1.desired_joints = data0.joint_positions

conf2 = jaxcon.Configuration(
  state_config = iCub_config.state_configs[2],
  duration = 4.0,
  foot_rect = iCub_config.foot_dimensions
)

conf3 = jaxcon.Configuration(
  state_config = iCub_config.state_configs[3],
  duration = 4.0,
  foot_rect = iCub_config.foot_dimensions
)

newJ2 = conf2.desired_joints[joint_mask]
newJ3 = conf3.desired_joints[joint_mask]

conf2.desired_joints = newJ2
conf3.desired_joints = newJ3

sM.add_configuration(conf1,1)
sM.add_configuration(conf2,2)
sM.add_configuration(conf3,3)

YOGA_END = 4
for i in range(YOGA_END):
  cur_conf = jaxcon.Configuration(
    state_config = iCub_config.state_configs[4],
    duration = 5.0,
    foot_rect = iCub_config.foot_dimensions
  )
  q_cur = iCub_config.q_list[i]
  mappedJ = q_cur[joint_mask]
  cur_conf.desired_joints = mappedJ
  sM.add_configuration(cur_conf,i+4)

blank_conf = jaxcon.Configuration(
  state_config = iCub_config.state_configs[5],
  duration = 2.0,
  foot_rect = iCub_config.foot_dimensions
)

sM.add_configuration(blank_conf, YOGA_END+4)

total_time = 0
full_hist = (jnp.empty((0, model.dofs())), jnp.empty((0,3)), jnp.empty((0,4)))
configurations = list(sM.configurations.items())
for conf_key, conf in configurations[:-1]:
  total_time += conf.duration
  #stateful simulation for each configuration
  q, b, o = sM.get_current_state_data(model)
  full_hist = (
    jnp.concatenate([full_hist[0], q],axis=0),
    jnp.concatenate([full_hist[1], b],axis=0),
    jnp.concatenate([full_hist[2], o],axis=0)
  )
  print(Style.BRIGHT + f"Q hist shape: {full_hist[0].shape}" + Style.RESET_ALL)


print(Style.BRIGHT + f"Total time: {total_time:.2f} s" + Style.RESET_ALL)

t_arr = jnp.arange(0.0, total_time, model.time_step)

q_hist = full_hist[0]
base_posList = full_hist[1]
base_quatList = full_hist[2]


# %%
# Simulate in mujoco
mjcf_string, assets = jaxsim.mujoco.ModelToMjcf.convert(
            model=model.built_from, # type: ignore
            cameras=jaxsim.mujoco.loaders.MujocoCamera.build_from_target_view(
                camera_name="robot_camera",
                lookat=[0, 0, 0.75],
                distance=2,
                azimuth=30,
                elevation=-10,
            ),
)

helper = jaxsim.mujoco.MujocoModelHelper.build_from_xml(
  mjcf_description = mjcf_string,assets=assets
)
helper.set_base_position(data0.base_position) # type: ignore

recorder = jaxsim.mujoco.MujocoVideoRecorder(
    model = helper.model,
    data = helper.data,
    fps = 80, 
    width = 1920,
    height = 1080,
)

print(Style.BRIGHT + Fore.YELLOW + "Combining frames..." + Style.RESET_ALL)

n_frames = int(t_arr[-1] * 80)
frame_ts = jnp.linspace(0, t_arr[-1], n_frames,endpoint=False)


frame_idx = jnp.round(frame_ts / model.time_step).astype(int)
frame_idx = jnp.clip(frame_idx, 0, t_arr.shape[0] - 1)

for i in tqdm(frame_idx):
  helper.set_joint_positions(
    positions = q_hist[i,:],joint_names = model.joint_names() # type: ignore
  )
  helper.set_base_position(position=base_posList[i,:]) # type: ignore
  try:
    helper.set_base_orientation(orientation=base_quatList[i,:]) # type: ignore
  except:
    break # just in case the robot simulation explodes
  recorder.record_frame(camera_name="robot_camera")

print(Style.BRIGHT + Fore.GREEN + "Video recording finished." + Style.RESET_ALL)
script_path = pathlib.Path(__file__).resolve()
repo_root = script_path.parent.parent

vids_dir = repo_root / ".vids"

vids_dir.mkdir(parents=True, exist_ok=True)

output_video = vids_dir / "iCub_yoga.mp4"

import mediapy as media
print(Style.BRIGHT + Fore.YELLOW + "Writing video..."  + Style.RESET_ALL)
media.write_video(output_video,recorder.frames,fps=recorder.fps)
print(Style.BRIGHT + Fore.GREEN + "Video written to: " + str(output_video) + Style.RESET_ALL)
