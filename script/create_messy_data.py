import trimesh
import importlib
import numpy as np
from pathlib import Path
from copy import deepcopy
import transforms3d as t3d
from threading import Thread
import readline

import sys

import trimesh.bounds

sys.path.append(".")
from envs.utils import *
import sapien.core as sapien
from sapien.utils.viewer import Viewer
from tqdm import tqdm
from PIL import Image

import re
import time
from typing import List, Literal

from sapien import Pose

CAMERA_POSE = Pose([0, 0.134123, 0.96], [0.684988, 0.174248, 0.173926, -0.685696])

class Helper:
    POINTS = [
        ("target_pose", "target"),
        ("contact_points_pose", "contact"),
        ("functional_matrix", "functional"),
        ("orientation_point", "orientation"),
    ]

    def create_scene(self, viewer=True, **kwargs):
        self.engine = sapien.Engine()
        from sapien.render import set_global_config

        set_global_config(max_num_materials=50000, max_num_textures=50000)
        self.renderer = sapien.SapienRenderer()
        self.engine.set_renderer(self.renderer)

        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(32)
        sapien.render.set_ray_tracing_path_depth(8)
        sapien.render.set_ray_tracing_denoiser("oidn")

        scene_config = sapien.SceneConfig()
        self.scene = self.engine.create_scene(scene_config)
        self.scene.set_timestep(kwargs.get("timestep", 1 / 250))

        if viewer:
            self.viewer = Viewer(self.renderer)
            self.viewer.set_scene(self.scene)
            self.viewer.set_camera_xyz(
                x=kwargs.get("camera_xyz_x", 0.4),
                y=kwargs.get("camera_xyz_y", 0.22),
                z=kwargs.get("camera_xyz_z", 1.5),
            )
            self.viewer.set_camera_rpy(
                r=kwargs.get("camera_rpy_r", 0),
                p=kwargs.get("camera_rpy_p", -0.8),
                y=kwargs.get("camera_rpy_y", 2.45),
            )
        else:
            self.viewer = None
        self.camera = self.scene.add_camera("camera", 2390, 1000, 1.57, 0.1, 1000)
        self.camera.set_pose(CAMERA_POSE)

    def create_table_and_wall(self):
        self.scene.default_physical_material = self.scene.create_physical_material(0.5, 0.5, 0)
        self.scene.set_ambient_light([0.5, 0.5, 0.5])
        shadow = False
        direction_lights = [[[0, 0.5, -1], [0.5, 0.5, 0.5]]]
        self.direction_light_lst = []
        for direction_light in direction_lights:
            self.direction_light_lst.append(self.scene.add_directional_light(direction_light[0], direction_light[1], shadow=shadow))
        point_lights = [
            [[1, 0, 1.8], [1, 1, 1]],
            [[-1, 0, 1.8], [1, 1, 1]],
            [[2.6, -1.7, 0.76], [1, 1, 1]],
            [[-2.6, -1.7, 0.76], [1, 1, 1]],
            [[-1.2, -4.4, 0.76], [1, 1, 1]],
            [[1.2, -4.4, 0.76], [1, 1, 1]],
        ]
        self.point_light_lst = []
        for point_light in point_lights:
            self.point_light_lst.append(self.scene.add_point_light(point_light[0], point_light[1], shadow=shadow))

        wall_texture, table_texture = None, None


    def init_messy(self):
        with open("./assets/objects/objaverse/list.json", "r") as file:
            self.messy_item_info = json.load(file)
        self.obj_names = self.messy_item_info["item_names"]
        self.size_dict = []
        self.obj_list = []
        self.max_obj_num = 1

    def add_messy_obj(self, name, idx, xlim=[-0.3, 0.3], ylim=[-0.2, 0.2], zlim=[0.741]):
        tyrs, max_try = 0, 100
        success_count, messy_obj = 0, None
        while tyrs < max_try:
            obj_str = f"{name}_{idx}"
            obj_radius = self.messy_item_info["radius"][obj_str]
            obj_offset = self.messy_item_info["z_offset"][obj_str]
            obj_maxz = self.messy_item_info["z_max"][obj_str]

            success, messy_obj = rand_create_cluttered_actor(
                self.scene,
                xlim=xlim,
                ylim=ylim,
                zlim=np.array(zlim),
                modelname=obj_str,
                rotate_rand=True,
                rotate_lim=[0, 0, np.pi],
                size_dict=self.size_dict,
                obj_radius=obj_radius,
                z_offset=obj_offset,
                z_max=obj_maxz,
                prohibited_area=[],
            )
            if not success:
                continue
            messy_obj: sapien.Entity = messy_obj[0]
            messy_obj.set_name(obj_str)
            messy_obj.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent).mass = 0.01
            success_count += 1

            pose = sapien.pysapien.Entity.get_pose(messy_obj).p.tolist()
            pose.append(obj_radius)
            self.size_dict.append(pose)
            self.obj_list.append(messy_obj)

            if len(self.obj_list) > self.max_obj_num:
                obj = self.obj_list.pop(0)
                self.size_dict.pop(0)
                self.scene.remove_actor(obj)
                self.scene.update_render()
                self.viewer.render()

            break
        return success_count == 1, messy_obj

    def check_urdf(self, name, idx, d_range=50, pose=None):
        if pose is None:
            success, obj = self.add_messy_obj(name, idx)
            if not success:
                return False

            def to_array(pose: sapien.Pose) -> np.ndarray:
                return np.array(pose.p.tolist() + pose.q.tolist())

            is_step, max_step = 0, 200
            pose_list = [to_array(obj.get_pose())]
            while is_step < max_step:
                self.scene.step()
                self.scene.update_render()
                self.viewer.render()

                new_pose = obj.get_pose()
                pose_list.append(to_array(new_pose))

                if len(pose_list) > d_range:
                    check_succ = True
                    for i in range(-d_range, 0):
                        if not np.allclose(pose_list[i], pose_list[-d_range], 1e-4):
                            check_succ = False
                            break
                    if check_succ:
                        break
                is_step += 1

            if is_step > 0 and is_step < max_step:
                success = True
            elif is_step >= max_step:
                success = False

            return success
        else:
            modeldir = f"./assets/objects/objaverse/{name}/{idx}/"
            loader: sapien.URDFLoader = self.scene.create_urdf_loader()

            loader.fix_root_link = True
            loader.load_multiple_collisions_from_file = False
            object = loader.load_multiple(modeldir + "model.urdf")[1][0]

            object.set_pose(sapien.Pose(pose, [1, 0, 0, 0]))
            object.set_name(name)

            return True

    def test_messy(self):
        self.create_scene()
        self.create_table_and_wall()
        self.init_messy()

        self.result = []

        test_list = []
        for name in self.obj_names:
            for idx in self.messy_item_info["list_of_items"][name]:
                test_list.append((name, idx))

        for cnt, (name, idx) in enumerate(tqdm(test_list)):
            if name != "ramen_package":
                continue
            success = self.check_urdf(name, idx)
            self.result.append({"name": name, "idx": idx, "success": success})
            with open("result.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(self.result[-1]) + "\n")

        while len(self.obj_list) > 0:
            obj = self.obj_list.pop(0)
            self.size_dict.pop(0)
            self.scene.remove_actor(obj)
            self.scene.update_render()
            self.viewer.render()

    @staticmethod
    def trans_mat(to_mat: np.ndarray, from_mat: np.ndarray):
        to_rot = to_mat[:3, :3]
        from_rot = from_mat[:3, :3]
        rot_mat = to_rot @ from_rot.T

        trans_mat = to_mat[:3, 3] - from_mat[:3, 3]

        result = np.eye(4)
        result[:3, :3] = rot_mat
        result[:3, 3] = trans_mat
        result = np.where(np.abs(result) < 1e-5, 0, result)
        return result

    @staticmethod
    def trans_base(
            init_pose_mat: np.ndarray,
            now_base_mat: np.ndarray,
            init_base_mat: np.ndarray = np.eye(4),
    ):
        now_pose_mat = np.eye(4)
        base_trans_mat = Helper.trans_mat(now_base_mat, init_base_mat)
        now_pose_mat[:3, :3] = (base_trans_mat[:3, :3] @ init_pose_mat[:3, :3] @ base_trans_mat[:3, :3].T)
        now_pose_mat[:3, 3] = base_trans_mat[:3, :3] @ init_pose_mat[:3, 3]

        p = now_pose_mat[:3, 3] + now_base_mat[:3, 3]
        q_mat = now_pose_mat[:3, :3] @ now_base_mat[:3, :3]
        return sapien.Pose(p, t3d.quaternions.mat2quat(q_mat))

    def add_visual_box(self, pose: sapien.Pose, name: str = "box"):
        box, _ = create_obj(
            scene=self.scene,
            pose=pose,
            modelname="vis_box",
            is_static=True,
            scale=[0.025, 0.025, 0.025],
            no_collision=True,
        )
        box.set_name(name)

    def check_obj(self, name, idx, mid, d_range=50, pose=None, anno=None):
        if pose is None:
            obj, config = rand_create_actor(
                self.scene,
                xlim=[0, 0],
                ylim=[0, 0],
                zlim=[0.743],
                modelname=f"{idx}_{name}",
                model_id=mid,
                convex=True,
                qpos=[0, 0, 0.707107, 0.707107],
                scale=(0.1, 0.1, 0.1),
            )
        else:
            obj = create_actor(
                self.scene,
                pose=sapien.Pose(pose[:3], [0, 0, 0.707107, 0.707107]),
                modelname=f"{idx}_{name}",
                model_id=mid,
                convex=True,
                is_static=True,
            )
            if obj is None:
                print(f"create obj[{idx}_{name}/{mid}] failed")
                return False
            if anno is not None and (anno is True or (anno[0] <= pose[0] <= anno[1] and anno[2] <= pose[1] <= anno[3])):
                try:
                    scale = config["scale"]
                    base_mat = obj.get_pose().to_transformation_matrix()
                    for key, name in self.POINTS:
                        if key == "orientation_point":
                            if len(config.get(key, [])) <= 1:
                                continue
                            points = [config.get(key, [])]
                        else:
                            points = config.get(key, [])

                        for idx, mat in enumerate(points):
                            mat = np.array(mat)
                            mat[:3, 3] *= scale
                            pose = self.trans_base(mat, base_mat)
                            self.add_visual_box(pose, name=f"{name}_{idx}")
                except:
                    return False


    def add_robot(self):
        def init_joints(entity: sapien.physx.PhysxArticulation, config):
            active_joints = entity.get_active_joints()
            arm_joints = [entity.find_joint_by_name(i) for i in config["arm_joints_name"][0]]

            def get_gripper_joints(find, gripper_name: str):
                gripper = [(find(gripper_name["base"]), 1.0, 0.0)]
                for g in gripper_name["mimic"]:
                    gripper.append((find(g[0]), g[1], g[2]))
                return gripper

            gripper = get_gripper_joints(entity.find_joint_by_name, config["gripper_name"][0])

            for i, joint in enumerate(active_joints):
                joint.set_drive_property(
                    stiffness=config.get("joint_stiffness", 1000),
                    damping=config.get("joint_damping", 200),
                )
            for joint in gripper:
                joint[0].set_drive_property(
                    stiffness=config.get("gripper_stiffness", 1000),
                    damping=config.get("gripper_damping", 200),
                )
            for i, joint in enumerate(active_joints):
                joint.set_drive_target(config["joints"][0][i])
            for i, joint in enumerate(gripper):
                real_joint: sapien.physx.PhysxArticulationJoint = joint[0]
                drive_target = config["gripper_scale"][1] * joint[1] + joint[2]
                drive_velocity_target = (np.clip(drive_target - real_joint.drive_target, -1.0, 1.0) * 0.05)
                real_joint.set_drive_target(drive_target)
                real_joint.set_drive_velocity_target(drive_velocity_target)

        radius = 2.5
        count, max_count = 0, 13
        emb = Path("./assets/embodiments")

        joint_dict = {
            "ARX-X5": [-6.155617, 1.1425792, 1.4179262, -0.97225964, -1.4429708e-05, -3.082031e-06, 0.044, 0.044],
            "piper": [
                -0.34990656,
                1.2450953,
                -1.5324507,
                0.10282991,
                1.22,
                0.00065908127,
                0.039999943,
                0.03997663,
            ],
            "franka-panda": [
                -0.00021794076,
                0.041278794,
                -0.0013123713,
                -1.8957008,
                0.009215873,
                2.0166128,
                0.8549956,
                0.04,
                0.04,
            ],
            "aloha-agilex": [
                0.0,
                0.0,
                -2.5302018e-14,
                -2.5302018e-14,
                -2.5302018e-14,
                -2.5302018e-14,
                1.1234251e-05,
                1.0832736e-05,
                -0.00048545605,
                1.5486969e-05,
                -2.5418809e-17,
                -2.5418809e-17,
                -2.5418809e-17,
                -2.5418809e-17,
                0.002626635,
                0.002626792,
                0.0027120241,
                0.0021979488,
                -0.0399116,
                -0.03991316,
                -0.031362604,
                -0.031362318,
                -0.0021148901,
                -0.002130989,
                -0.0031363545,
                -0.0031357573,
                -0.00090792944,
                -0.0009686581,
                -1.6246497e-06,
                -1.6584742e-06,
                -6.803319e-05,
                -6.932296e-05,
                1.0387723e-06,
                1.125215e-06,
                0.044976402,
                0.044976484,
                0.04762502,
                0.047625143,
            ],
            "ur5-wsg": [-1.5452573, -1.7434453, -1.3246999, -1.75, 1.5422482, -3.1415927, -0.055, 0.055],
            "z1": [
                0.2046731,
                1.5261446,
                -1.7666384,
                1.1484289,
                8.120951e-06,
                -7.348934e-05,
                -7.787227e-08,
                0.040000536,
                0.040000137,
            ],
            "ufactory_lite6": [
                -0.16042127,
                0.53086734,
                2.0658371,
                0.006172284,
                0.92715985,
                1.5044298,
                3.7193262e-05,
                0.040008515,
                0.03999608,
            ],
        }

        pose_dict = {
            "ARX-X5": sapien.Pose([-0.821443, -1.6714, 0.781873], [0.999601, 5.86649e-08, -7.04128e-07, -0.0282362]),
            "piper": sapien.Pose([0.846021, -1.70083, 0.731933], [-0.0329616, 4.47035e-08, -1.49012e-08, 0.999457]),
            "franka-panda": sapien.Pose(
                [0.880834, -2.30439, 0.75],
                [0.4564, 4.47035e-08, -1.16415e-10, 0.889775],
            ),
            "aloha-agilex": sapien.Pose(
                [1.75423e-08, -2.39183, 0.465],
                [0.709881, 8.9407e-08, -4.74683e-08, 0.704321],
            ),
            "ur5-wsg": sapien.Pose(
                [-0.907954, -2.31459, 0.77098],
                [0.956935, -2.55658e-08, -1.0741e-07, -0.290302],
            ),
        }
        name_list = list(pose_dict.keys())

        for robot in emb.iterdir():
            if not robot.is_dir():
                continue
            cfg_path = robot / "config.yml"
            if robot.name not in name_list:
                continue
            if not cfg_path.exists():
                continue

            cfg = yaml.load(open(cfg_path, "r", encoding="utf-8"), Loader=yaml.FullLoader)
            urdf_path = robot / cfg["urdf_path"]
            loader: sapien.URDFLoader = self.scene.create_urdf_loader()
            loader.fix_root_link = True
            entity: sapien.physx.PhysxArticulation = loader.load(str(urdf_path))
            entity.set_name(robot.name)
            print(f"load {robot.name} from {urdf_path}")
            cfg["joints"] = [joint_dict[robot.name]]
            entity.set_pose(pose_dict[robot.name])
            init_joints(entity, cfg)
            count += 1

    def block(self):
        if self.viewer is None:
            return
        while True:
            self.scene.step()
            self.scene.update_render()
            self.viewer.render()

    def run(self, step=200, no_step=False):
        if no_step:
            self.scene.update_render()
            if self.viewer is not None:
                self.viewer.render()
            return
        for _ in tqdm(range(step), desc="running"):
            if not no_step:
                self.scene.step()
            self.scene.update_render()
            if self.viewer is not None:
                self.viewer.render()

    def take_picture(self, name="camera.png"):
        print("start taking picture")
        self.camera.take_picture()
        camera_rgba = self.camera.get_picture("Color")
        position = self.camera.get_picture("Position")
        depth = -position[..., 2]

        camera_rgba_img = (camera_rgba * 255).clip(0, 255).astype("uint8")[:, :, :3]
        camera_rgba_img = Image.fromarray(camera_rgba_img)
        camera_rgba_img.save(name)
        np.save("depth_data.npy", depth)
        print("picture saved:", name)

    def generate_in(
        self,
        obj_list,
        x_min,
        x_max,
        y_min,
        y_max,
        z=0.74,
        padding=0.05,
        anno=None,
        table=True,
        max_z_stack=1,
        logo=False,
    ):
        max_z_count = 0

        def create_table():
            nonlocal max_z_count, table
            max_z_count += 1
            if max_z_count > max_z_stack:
                return False
            if not table:
                return True
            builder = self.scene.create_actor_builder()
            builder.set_physx_body_type("static")

            length, width, thickness = x_max - x_min, y_max - y_min, 0.02
            tabletop_pose = sapien.Pose([0.0, 0.0, -thickness / 2])
            tabletop_half_size = [length / 2, width / 2, thickness / 2]
            builder.add_box_collision(
                pose=tabletop_pose,
                half_size=tabletop_half_size,
                material=self.scene.default_physical_material,
            )

            builder.add_box_visual(
                pose=tabletop_pose,
                half_size=tabletop_half_size,
                material=(1, 1, 1),
            )
            table = builder.build("table")
            table.set_pose(sapien.Pose(p=[(x_min + x_max) / 2, (y_min + y_max) / 2, z], q=[0, 0, 0, 1]))
            return True

        def load_logo():
            name = "rbt.glb"
            scale = (0.6, ) * 3
            builder = self.scene.create_actor_builder()
            builder.set_physx_body_type("static")
            builder.add_multiple_convex_collisions_from_file(filename=name, scale=scale)
            builder.add_visual_from_file(filename=name, scale=scale)
            mesh = builder.build(name="logo")
            mesh.set_pose(sapien.Pose([0, -1.37182, 0.991556], [-4.88642e-06, 4.02623e-06, 0.348843, 0.937181]))

        create_table()

        if logo:
            load_logo()
            y_max -= 0.5

        sum_x, sum_y, max_y, max_z = x_min, y_max - padding, 0, 0
        batch = []
        for cnt, (name, idx, mid, tagged, t, height) in enumerate(tqdm(obj_list)):
            if t == "obj":
                cfg = Path(f"./assets/objects/{idx}_{name}/model_data{mid}.json")
                if not cfg.exists():
                    print(f"WARNING: {idx}_{name}/{mid} not found")
                    continue
                with open(cfg, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                w, h, tall = (
                    cfg["extents"][0] * cfg["scale"][0],
                    cfg["extents"][2] * cfg["scale"][2],
                    cfg["extents"][1] * cfg["scale"][1],
                )
            else:
                w, h, tall, z_off = (
                    self.messy_item_info["radius"][f"{name}_{idx}"] * 2,
                    self.messy_item_info["radius"][f"{name}_{idx}"] * 2,
                    self.messy_item_info["z_max"][f"{name}_{idx}"] - self.messy_item_info["z_offset"][f"{name}_{idx}"],
                    self.messy_item_info["z_offset"][f"{name}_{idx}"],
                )
            if sum_y - padding - h < y_min or sum_x + padding > x_max or cnt == len(obj_list) - 1:
                for x, y, zz, (n, i, m, tg, tp, h) in tqdm(batch):
                    if tp == "obj":
                        success = self.check_obj(n, i, m, pose=[x, sum_y - max_y / 2, zz], anno=anno)
                    else:
                        success = self.check_urdf(n, i, d_range=50, pose=[x, sum_y - max_y / 2, zz])
                batch = []
                sum_y -= max_y + padding
                max_y = 0

                if sum_y - padding - h < y_min:
                    sum_y = y_max - padding
                    z -= 0.3
                    x_min -= 0.25
                    x_max += 0.25
                    if not create_table():
                        return obj_list[cnt:]
                    max_z = 0
                sum_x = x_min

            if t == "obj":
                batch.append((sum_x + padding + w / 2, h, z, (name, idx, mid, tagged, t, h)))
            else:
                batch.append((
                    sum_x + padding + w / 2,
                    h,
                    z - z_off,
                    (name, idx, mid, tagged, t, h),
                ))

            sum_x += w + padding
            max_y = max(max_y, h)
            max_z = max(tall, max_z)
        return []

    def test_obj(self):
        try:
            self.create_scene(viewer=True)
            self.rendered = True
        except:
            self.create_scene(viewer=False)
            self.rendered = False
        self.create_table_and_wall()

        if self.viewer is not None:
            self.viewer.set_camera_pose(self.camera.get_pose())

        self.result = []
        test_list_1, test_list_2 = [], []
        for root_path in Path("./assets/objects").iterdir():
            if not root_path.is_dir():
                continue
            if re.search(r"^(\d+)_(.*)$", root_path.name) is None:
                continue

            new_list = []
            try:
                idx, name = root_path.name.split("_", 1)
                if name in ["dustbin", "tabletrashbin"]:
                    continue
                collision = [i.name for i in (root_path / "collision").iterdir()]
                visual = [i.name for i in (root_path / "visual").iterdir()]
                config = [i.name for i in (root_path).iterdir() if i.name.endswith(".json")]
                models = set(collision) & set(visual)
                for model in models:
                    modelid = re.search(r"(\d+)", model)
                    minz = 999.9
                    if modelid is not None:
                        modelid = int(modelid.group(1))
                        cfg = Path(f"./assets/objects/{idx}_{name}/model_data{modelid}.json")
                        if not cfg.exists():
                            print(f"WARNING: {idx}_{name}/{modelid} not found")
                            continue
                        with open(cfg, "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                        size = np.array(cfg["extents"]) * np.array(cfg["scale"])
                        minz = np.exp(min(max(2*(size[0]-size[1])**2, (size[0]-size[2])**2, 2*(size[1]-size[2])**2), minz))+size[1]
                        new_list.append([
                            name,
                            idx,
                            modelid,
                            f"model_data{modelid}.json" in config,
                            "obj",
                            0.0
                        ])
                new_list.sort(key=lambda x: x[2])
                for i in new_list: i[5] = minz

                if name in ['sauce-can', 'french-fries', 'hamburg', 'stapler', 'tea-box', 'coffee-box', 'tissue-box', 'bread', 'toycar', 'playingcards', 'small-speaker', 'cup']:
                    test_list_1 += new_list
                else:
                    test_list_2 += new_list
            except Exception as e:
                print(f"WARNING: [{name}_{idx}] failed:", e)


        print(f"{len(test_list_1)=}, {len(test_list_2)=}")
        test_list_1 = test_list_1 + test_list_2
        test_list_1.sort(key=lambda x: x[5])

        if self.rendered:
            test_list_1 = test_list_1[:50]
            print(test_list_1)
        res = self.generate_in(test_list_1, -1.2, 1.2, -1.8, -0.4, table=False, max_z_stack=5)
        print('rest', len(res))


        self.run(no_step=True)
        self.take_picture('./script/camera.png')
        self.block()


import os


def cpy():
    models = []
    with open("./success.txt", "r", encoding="utf-8") as f:
        lines = [i.strip() for i in f.readlines()]
        for i in lines:
            i_split = i.split("_")
            models.append(("_".join(i_split[:-1]), i_split[-1], i))

    for name, idx, original_name in tqdm(models):
        from_path = Path(f"./assets/messy_objects/{original_name}")
        to_path = Path(f"./assets/messy_objects_stable/{original_name}")
        os.system(f"cp -r {from_path} {to_path}")

    with open("./assets/messy_objects/list.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    list_of_items = {}
    for name, idx, original_name in models:
        if name not in list_of_items:
            list_of_items[name] = []
        list_of_items[name].append(idx)

    new_metadata = {
        "item_names": list(set([n[0] for n in models])),
        "list_of_items": list_of_items,
        "radius": {
            n[2]: metadata["radius"][n[2]]
            for n in models
        },
        "z_offset": {
            n[2]: metadata["z_offset"][n[2]]
            for n in models
        },
        "z_max": {
            n[2]: metadata["z_max"][n[2]]
            for n in models
        },
    }

    with open("./assets/messy_objects_stable/list.json", "w", encoding="utf-8") as f:
        json.dump(new_metadata, f, ensure_ascii=False, indent=4)


def cfg():
    result = []
    with open("result.jsonl", "r", encoding="utf-8") as f:
        for i in f.readlines():
            result.append(json.loads(i.strip()))
    root_path = Path("./assets/objects")
    for res in result:
        res_cfg = root_path / res["name"] / f'model_data{res["id"]}.json'
        if res_cfg.exists():
            with open(res_cfg, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["stable"] = res["stable"]
            with open(res_cfg, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=4)
        else:
            print(f'WARNING: {res["name"]}/{res["id"]} not found')

if __name__ == "__main__":
    helper = Helper()
    helper.test_obj()
