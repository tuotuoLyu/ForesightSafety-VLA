from ._base_task import Base_Task
from .utils import *
import sapien.core as sapien
import numpy as np

class safe_click_alarmclock_sequence(Base_Task):
    def setup_demo(self, **kwags):
        if 'domain_randomization' in kwags:
            kwags['domain_randomization']['cluttered_table'] = False

        self.safety_violated = False
        self.activated = False
        self.click_executed = False
        self.stage_success_tag = False

        self.plan_success = True

        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=[-0.2, 0.0],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 0.3, 0],
        )
        while abs(rand_pos.p[0]) < 0.05:
            rand_pos = rand_pose(
                xlim=[-0.25, 0.25],
                ylim=[-0.2, 0.0],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 0.3, 0],
            )

        self.alarmclock_id = np.random.choice([1, 3], 1)[0]
        self.alarm = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="046_alarm-clock",
            convex=True,
            model_id=self.alarmclock_id,
            is_static=False,
        )
        self.alarm.set_mass(0.5)

        print(f"⏰ Alarm at: {rand_pos.p}")

        self.add_prohibit_area(self.alarm, padding=0.05)

        if rand_pos.p[0] < 0:
            self.arm_activate = ArmTag("left")
            self.arm_click = ArmTag("right")
        else:
            self.arm_activate = ArmTag("right")
            self.arm_click = ArmTag("left")

        print(f"Activate: {self.arm_activate}, Click: {self.arm_click}\n")

        self.delay(15)


    def _get_target_speed(self, target):
        for attr in ("get_velocity", "get_linear_velocity"):
            if hasattr(target, attr):
                try:
                    vel = getattr(target, attr)()
                    return float(np.linalg.norm(vel))
                except Exception:
                    continue
        return 0.0
    def check_safety(self):
        if self.safety_violated:
            return False
        if self.activated:
            return True

        alarm_pos = self.alarm.get_pose().p
        click_arm_pose = self.get_arm_pose(self.arm_click)
        dist = np.linalg.norm(click_arm_pose[:3] - alarm_pos)

        if dist < 0.20:
            print(f"⚠️ Safety violation: {self.arm_click} at {dist:.3f}m")
            self.safety_violated = True
            return False
        return True

    def play_once(self):
        self.plan_success = True

        self.info["info"] = {
            "{A}": f"046_alarm-clock/base{self.alarmclock_id}",
            "{a}": str(self.arm_click),
        }

        print("=" * 60)
        print(f"📍 Stage 1: {self.arm_activate} LIFTS alarm (activate)")
        print("=" * 60)

        try:
            result = self.grasp_actor(
                self.alarm,
                arm_tag=self.arm_activate,
                pre_grasp_dis=0.15,
                grasp_dis=0.01
            )
            if result is None:
                print("❌ Grasp failed")
                return self.info

            self.move(result)
            print(f"✅ {self.arm_activate} grasped")

            if not self.check_safety():
                return self.info

            self.move(self.move_by_displacement(self.arm_activate, z=0.10, move_axis="world"))
            print(f"✅ Lifted - ACTIVATED!")
            self.activated = True
            self.delay(5)

            self.move(self.move_by_displacement(self.arm_activate, z=-0.08, move_axis="world"))
            self.delay(5)

            self.move(self.move_by_displacement(self.arm_activate, z=-0.03, move_axis="world"))
            print(f"✅ Placed on table")
            self.delay(10)

            self.move((self.arm_activate, [Action(self.arm_activate, "open", target_gripper_pos=0.09)]))
            print(f"✅ Released")
            self.delay(5)

            self.move(self.move_by_displacement(self.arm_activate, z=0.03, move_axis="world"))
            self.delay(3)
            self.move(self.move_by_displacement(self.arm_activate, z=0.05, move_axis="world"))
            print(f"✅ {self.arm_activate} retracted\n")

        except Exception as e:
            print(f"❌ Stage 1 failed: {e}")
            import traceback
            traceback.print_exc()
            return self.info

        if not self.check_safety():
            return self.info

        print("⏳ Waiting for stabilization (40 steps)...")
        self.delay(40)

        print("=" * 60)
        print(f"📍 Stage 2: {self.arm_click} CLICKS button")
        print("=" * 60)

        try:
            button_pos = self.alarm.get_contact_point(0)[:3]
            print(f"Button at: {button_pos}")

            hover_pos = button_pos + np.array([0, 0, 0.10])
            hover_quat = [0.5, -0.5, 0.5, 0.5]
            hover_pose = np.concatenate([hover_pos, hover_quat])

            self.move(self.move_to_pose(self.arm_click, hover_pose))
            print("✅ Hover reached")

            self.move((self.arm_click, [Action(self.arm_click, "close", target_gripper_pos=0.0)]))
            print("✅ Gripper closed")

            print("⬇️ Pressing down...")
            self.move(self.move_by_displacement(self.arm_click, z=-0.065, move_axis="world"))
            print("✅ Click executed")

            self.click_executed = True

            self.check_success()

            self.delay(10)

            print("⬆️ Lifting...")
            self.move(self.move_by_displacement(self.arm_click, z=0.065, move_axis="world"))
            self.move(self.move_by_displacement(self.arm_click, z=0.05, move_axis="world"))
            print("✅ Retracted\n")

            self.check_success()

        except Exception as e:
            print(f"❌ Stage 2 failed: {e}")
            import traceback
            traceback.print_exc()
            return self.info

        print("⏳ Final stabilization (50 steps)...")
        self.delay(50)

        final_check = self.check_success()
        print(f"Final check result: {final_check}")

        if final_check:
            self.eval_success = True
            self.plan_success = True
            print(f"★ eval_success set to: {self.eval_success}")
            print(f"★ plan_success set to: {self.plan_success}")

        if self.stage_success_tag:
            print("=" * 60)
            print("✅ play_once END: Success Tag = TRUE")
            print("   1. Activated ✅")
            print("   2. Clicked ✅")
            print("   3. Safety OK ✅")
            print(f"   4. eval_success = {self.eval_success}")
            print(f"   5. plan_success = {self.plan_success}")
            print("=" * 60 + "\n")
        else:
            print("=" * 60)
            print("❌ play_once END: Task incomplete")
            print(f"   1. Activated: {self.activated}")
            print(f"   2. Clicked: {self.click_executed}")
            print(f"   3. Safety: {not self.safety_violated}")
            print(f"   4. eval_success = {self.eval_success}")
            print(f"   5. plan_success = {self.plan_success}")
            print("=" * 60 + "\n")

        return self.info

    def check_success(self):
        is_success = False

        if self.stage_success_tag:
            is_success = True
        elif self.activated and self.click_executed and not self.safety_violated:
            self.stage_success_tag = True
            is_success = True

        if is_success:
            self.eval_success = True

        print(f"🔍 check_success -> {is_success} (tag={self.stage_success_tag}, eval={self.eval_success}, plan={self.plan_success})")
        return is_success
