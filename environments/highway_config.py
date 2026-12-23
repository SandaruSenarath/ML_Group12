ENV_CONFIG = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 2,
        "features": [
            "presence",
            "x",
            "y",
            "vx",
            "vy",
            "heading",
            "long_off",
            "lat_off",
            "ang_off"

        ],
        "absolute": False,
        "normalize": True,
        "order": "sorted"
    },

    "action": {
        "type": "ContinuousAction",
        "longitudinal": False,
        "lateral": True,
        "target_speeds": [0, 5, 10]
    },

    "duration": 300,
    "controlled_vehicles": 1,
    "other_vehicles": 1,

    "collision_reward": -1,
    "lane_centering_cost": 4,
    "lane_centering_reward": 1,
    "action_reward": -0.3,
    "speed_limit": 10.0,

    "terminate_off_road": True
}