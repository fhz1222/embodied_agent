"""开发集任务（依据 phase1/feasibility/REPORT.md）。

- S2：开发集先只用罐、瓶、盒装饮料；奶油奶酪、黄油是 Phase 1 难点，单独列在 HARD_TASKS。
- S5：三只杯子 → 左盘 / 右盘。
- S6：只用“放到盘子上”；放到桌面区域的任务等 Place 落点选择与直立判定验证后再加入。

最终测试集另建（不同的目标组合与指令措辞，使用 TEST_INITS），发布前才运行。
"""

from .spec import Location, Scene, TaskSpec

S2 = Scene(
    "S2", "libero_10", 0,
    objects={
        "alphabet_soup": "alphabet_soup_1", "tomato_sauce": "tomato_sauce_1", "ketchup": "ketchup_1",
        "milk": "milk_1", "orange_juice": "orange_juice_1",
        "cream_cheese": "cream_cheese_1", "butter": "butter_1",
    },
    locations={"basket": Location("basket_1", "container", "In", "basket_1_contain_region")},
)

S5 = Scene(
    "S5", "libero_10", 4,
    objects={"white_mug": "porcelain_mug_1", "red_mug": "red_coffee_mug_1", "yellow_white_mug": "white_yellow_mug_1"},
    locations={
        "left_plate": Location("plate_1", "surface", "On", "plate_1"),
        "right_plate": Location("plate_2", "surface", "On", "plate_2"),
    },
)

S6 = Scene(
    "S6", "libero_10", 6,
    objects={"white_mug": "porcelain_mug_1", "red_mug": "red_coffee_mug_1", "chocolate_pudding": "chocolate_pudding_1"},
    locations={
        "plate": Location("plate_1", "surface", "On", "plate_1"),
        "plate_left_area": Location("living_room_table_plate_left_region", "region", "On",
                                    "living_room_table_plate_left_region"),
        "plate_right_area": Location("living_room_table_plate_right_region", "region", "On",
                                     "living_room_table_plate_right_region"),
    },
)

DEV_TASKS = {t.task_id: t for t in [
    TaskSpec("s2_soup_tomato", S2, "put both the alphabet soup and the tomato sauce in the basket",
             (("alphabet_soup", "basket"), ("tomato_sauce", "basket"))),
    TaskSpec("s2_ketchup_milk", S2, "put the ketchup and the milk in the basket",
             (("ketchup", "basket"), ("milk", "basket"))),
    TaskSpec("s5_white_left_yellow_right", S5,
             "put the white mug on the left plate and put the yellow and white mug on the right plate",
             (("white_mug", "left_plate"), ("yellow_white_mug", "right_plate"))),
    TaskSpec("s5_red_left_white_right", S5, "put the red mug on the left plate and the white mug on the right plate",
             (("red_mug", "left_plate"), ("white_mug", "right_plate"))),
    TaskSpec("s6_red_mug_plate", S6, "put the red mug on the plate", (("red_mug", "plate"),)),
    TaskSpec("s6_pudding_plate", S6, "put the chocolate pudding on the plate", (("chocolate_pudding", "plate"),)),
]}

# Phase 1 难点：达不到 95% 就从开发集移除并在报告中写明
HARD_TASKS = {t.task_id: t for t in [
    # 三件较高物品放进小篮子：装箱问题，E000 基线 15/25（2026-12-03）
    TaskSpec("s2_three_items", S2, "put the alphabet soup, the orange juice and the ketchup in the basket",
             (("alphabet_soup", "basket"), ("orange_juice", "basket"), ("ketchup", "basket"))),
    TaskSpec("s2_cream_cheese_butter", S2, "put the cream cheese and the butter in the basket",
             (("cream_cheese", "basket"), ("butter", "basket"))),
    TaskSpec("s6_mug_right_area", S6, "put the white mug to the right of the plate",
             (("white_mug", "plate_right_area"),)),
]}

ALL_TASKS = {**DEV_TASKS, **HARD_TASKS}
