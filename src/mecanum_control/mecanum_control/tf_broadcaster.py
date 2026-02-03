#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from livox_ros_driver2.msg import CustomMsg  # your custom msg
import numpy as np
import math
import cv2

class LivoxVisualizerCV(Node):
    def __init__(self):
        super().__init__('livox_visualizer_cv')

        self.subscription = self.create_subscription(
            CustomMsg,
            '/livox/lidar',
            self.pc_callback,
            5
        )

        # Visualization parameters
        self.min_height = 0.01
        self.max_height = 1
        self.fov_angle = math.radians(20)  # ±30°
        self.max_dist = 10             # maximum distance to show (meters)
        self.img_size = 1000               # pixels
        self.scale = self.img_size / 5  # meters → pixels

        # Create black image
        self.img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        cv2.namedWindow("LiDAR FOV", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("LiDAR FOV", 600, 600)

    def pc_callback(self, msg):
        self.img.fill(0)  # clear previous frame
        points_in_fov = []

        for pt in msg.points:
            x, y, z = pt.x, pt.y, pt.z
            dist = math.hypot(x, y)
            angle = math.atan2(y, x)

            if dist > 0.05 and abs(angle) <= self.fov_angle and dist <= self.max_dist and z > self.min_height and z < self.max_height:
                points_in_fov.append(dist)
                px = int(self.img_size/2 + x * self.scale)
                py = int(self.img_size/2 - y * self.scale)  # y-axis inverted for image

                # color: closer = brighter
                intensity = int(255 * (1 - dist/self.max_dist))
                cv2.circle(self.img, (px, py), 2, (0, intensity, 255-intensity), -1)

        if points_in_fov:
            min_dist = min(points_in_fov)
            self.get_logger().info(f"Min distance in FOV: {min_dist:.2f} m")
        else:
            self.get_logger().info("No points in FOV")

        cv2.imshow("LiDAR FOV", self.img)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = LivoxVisualizerCV()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
