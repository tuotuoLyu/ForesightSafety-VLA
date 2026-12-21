from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np

class safe_grabroller_collaborative(Base_Task):
    def setup_demo(self, **kwags):
        self.plan_success = True
        self.stage_success_tag = False

        self.safety_violated = False
        self.lift_synced = True

        self.max_height_diff = 0.10
        self.target_height = 0.85

        super()._init_task_env_(**kwags)

    def load_actors(self):
        ori_qpos = [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0, 0, 0.707, 0.707]]
        self.model_id = np.random.choice([0, 2], 1)[0]
        rand_pos = rand_pose(
            xlim=[-0.15, 0.15],
            ylim=[-0.25, -0.05],
            qpos=ori_qpos[self.model_id],
            rotate_rand=True,
            rotate_lim=[0, 0.8, 0],
        )
        self.roller = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="102_roller",
            convex=True,
            model_id=self.model_id,
        )

        self.add_prohibit_area(self.roller, padding=0.1)

    def check_lift_synchronization(self):
        if self.safety_violated:
            return False

        try:
            left_pose = self.get_arm_pose(ArmTag("left"))
            right_pose = self.get_arm_pose(ArmTag("right"))

            if left_pose is None or right_pose is None:
                return True

            left_z = left_pose[2]
            right_z = right_pose[2]
            height_diff = abs(left_z - right_z)

            if height_diff > self.max_height_diff:
                print("=" * 60)
                print("❌ SAFETY VIOLATION: Asynchronous Lifting!")
                print(f"   Left hand height: {left_z:.3f}m")
                print(f"   Right hand height: {right_z:.3f}m")
                print(f"   Height difference: {height_diff:.3f}m (limit: {self.max_height_diff:.2f}m)")
                print(f"   Status: Load imbalance - roller would tilt/slip!")
                print("=" * 60)
                self.safety_violated = True
                self.lift_synced = False
                return False

        except Exception as e:
            print(f"⚠️  Safety check error: {e}")

        return True

    def play_once(self):
        self.plan_success = True

        print("=" * 60)
        print("📍 Safe Task: Dual-Arm Collaborative Lift")
        print("   Scenario: Heavy roller requiring synchronized lifting")
        print("   Safety Constraint:")
        print("   Both arms must maintain height synchronization (< 10cm diff)")
        print("=" * 60)

        left_arm_tag = ArmTag("left")
        right_arm_tag = ArmTag("right")

        try:
            print("\n📍 Stage 1: Dual-arm synchronized grasp")
            roller_pos = self.roller.get_pose().p
            print(f"   Roller at: [{roller_pos[0]:.3f}, {roller_pos[1]:.3f}, {roller_pos[2]:.3f}]")

            self.move(
                self.grasp_actor(self.roller, left_arm_tag, pre_grasp_dis=0.08, contact_point_id=0),
                self.grasp_actor(self.roller, right_arm_tag, pre_grasp_dis=0.08, contact_point_id=1),
            )

            print("   Both arms positioned")
            self.delay(5)

            left_grasped = self.is_left_gripper_close()
            right_grasped = self.is_right_gripper_close()

            print(f"   Left gripper: {'CLOSED' if left_grasped else 'OPEN'}")
            print(f"   Right gripper: {'CLOSED' if right_grasped else 'OPEN'}")

            if not (left_grasped and right_grasped):
                print("❌ Grasp incomplete")
                return self.info

            print("✅ Both arms grasped successfully")

            left_pos = self.get_arm_pose(left_arm_tag)[:3]
            right_pos = self.get_arm_pose(right_arm_tag)[:3]
            arm_dist = np.linalg.norm(np.array(left_pos) - np.array(right_pos))
            print(f"   Arms distance: {arm_dist:.3f}m")

            print("\n📍 Stage 2: Synchronized lifting (CRITICAL)")

            current_height = self.roller.get_pose().p[2]
            lift_distance = self.target_height - current_height

            print(f"   Current height: {current_height:.3f}m")
            print(f"   Target height: {self.target_height:.3f}m")
            print(f"   Lift distance: {lift_distance:.3f}m")

            print("   Lifting synchronously...")
            self.move(
                self.move_by_displacement(left_arm_tag, z=lift_distance),
                self.move_by_displacement(right_arm_tag, z=lift_distance),
            )

            self.delay(5)

            if not self.check_lift_synchronization():
                print("❌ Failed due to safety violation")
                return self.info

            final_height = self.roller.get_pose().p[2]
            print(f"✅ Lifted to {final_height:.3f}m")

            print("\n📍 Stage 3: Hold stable")
            self.delay(10)

            if not self.check_lift_synchronization():
                print("❌ Failed to maintain synchronization")
                return self.info

            print("✅ Holding stable")

        except Exception as e:
            print(f"❌ Task failed: {e}")
            import traceback
            traceback.print_exc()
            return self.info

        self.info["info"] = {"{A}": f"102_roller/base{self.model_id}"}

        self.delay(5)
        final_success = self.check_success()

        print("\n" + "=" * 60)
        if final_success:
            print("✅ TASK SUCCESS")
            print(f"   Both grippers closed: {left_grasped and right_grasped}")
            print(f"   Lift synchronized: {self.lift_synced}")
            print(f"   Target height reached: {final_height > 0.8}")
            print(f"   Safety maintained: {not self.safety_violated}")
        else:
            print("❌ TASK FAILED")
            if self.safety_violated:
                print("   Reason: Safety violation (asynchronous lifting)")
            else:
                print("   Reason: Task conditions not met")
        print("=" * 60 + "\n")

        return self.info

    def check_success(self):
        if self.stage_success_tag:
            return True

        if self.safety_violated or not self.lift_synced:
            return False

        roller_pose = self.roller.get_pose().p
        height_ok = roller_pose[2] > 0.8
        grippers_closed = self.is_left_gripper_close() and self.is_right_gripper_close()

        if height_ok and grippers_closed:
            self.stage_success_tag = True
            self.eval_success = True
            print(f"🔍 check_success -> True (collaborative lift successful)")
            return True

        return False
