#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from geometry_msgs.msg import Pose, PoseStamped
from sensor_msgs.msg import PointCloud2
import tf2_ros
import math
import numpy as np
import struct
import cv2
import yaml
from scipy.ndimage import binary_dilation
import heapq
import time

class AutonomousNavigator(Node):
    def __init__(self):
        super().__init__('autonomous_navigator')

        # ---------- PARAMETERS ----------
        self.goal_flag = False
        self.const_goal = 0.0
        self.YAW_TOL = 0.25          # rad
        self.GOAL_DIST = 0.25       # meters
        self.MAX_FWD = 1.0        # normalized
        self.MAX_W = 0.5           # normalized
        self.STOP_DIST = 0.2       # obstacle stop distance
        self.FRONT_ANGLE = math.radians(30)  # +-30 deg front
        self.ROTATE_PAUSE = 0.01    # seconds to wait after rotation
        self.robot_frame = 'body'
        self.map_frame = 'map'
        self.map_yaml = 'map.yaml'

        # Robot footprint
        self.robot_length = 0.07
        self.robot_width = 0.07
        self.safety_margin = 0.18

        # ---------- STATE ----------
        self.goal = None
        self.state = "IDLE"
        self.path = []
        self.path_index = 0
        self.min_obstacle_dist = 0.5
        self.last_rotate_time = 0.0

        # ---------- TF ----------
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ---------- SUBS ----------
        self.create_subscription(PoseStamped, '/goal_pose', self.goal_cb, 10)
        self.create_subscription(PointCloud2, '/livox/lidar', self.pc_cb, 5)

        # ---------- PUBS ----------
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.path_pub = self.create_publisher(Path, 'path', 10)

        # ---------- LOAD GRID ----------
        self.grid, self.resolution, self.origin_x, self.origin_y = self.load_static_grid()

        # ---------- TIMER ----------
        self.create_timer(0.05, self.control_loop)
        self.create_timer(0.1, self.visualize_loop)

        self.get_logger().info("Autonomous navigator ready")

    # ================= MAP LOADING + INFLATION =================
    def load_static_grid(self):
        with open(self.map_yaml, 'r') as f:
            map_data = yaml.safe_load(f)

        map_img_path = map_data['image']
        resolution = map_data['resolution']
        origin_x, origin_y = map_data['origin'][:2]
        negate = map_data.get('negate', 0)
        occ_thresh = map_data.get('occupied_thresh', 0.65)

        img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError("Map image not found")

        img_norm = img / 255.0
        grid = np.zeros_like(img, dtype=np.uint8)

        if negate == 0:
            grid[img_norm >= occ_thresh] = 1
        else:
            grid[img_norm <= 1 - occ_thresh] = 1

        # Inflate obstacles
        robot_radius = math.sqrt((self.robot_length/2)**2 + (self.robot_width/2)**2) + self.safety_margin
        inflation_cells = int(math.ceil(robot_radius / resolution))
        y, x = np.ogrid[-inflation_cells:inflation_cells+1, -inflation_cells:inflation_cells+1]
        kernel = (x**2 + y**2) <= inflation_cells**2
        inflated = binary_dilation(grid.astype(bool), structure=kernel)
        inflated_grid = inflated.astype(np.uint8)

        self.map_display = cv2.cvtColor(inflated_grid*255, cv2.COLOR_GRAY2BGR)
        self.get_logger().info(f"Grid loaded: {inflated_grid.shape}, occupied={np.count_nonzero(inflated_grid)}")
        return inflated_grid, resolution, origin_x, origin_y

    # ================= GOAL CALLBACK =================
    def goal_cb(self, msg):
        self.goal = msg.pose.position
        self.state = "ROTATE"
        self.path = []
        self.path_index = 0
        self.last_rotate_time = 0.0
        self.get_logger().info(f"Goal received: ({self.goal.x:.2f}, {self.goal.y:.2f})")

        # Plan path
        robot_pose = self.get_robot_pose()
        if robot_pose:
            rx, ry, _ = robot_pose
            start = self.world_to_grid(rx, ry)
            goal = self.world_to_grid(self.goal.x, self.goal.y)
            self.path = self.astar(start, goal)
            try:
                self.path = self.path[10:]
                self.path = self.smooth_path(self.path)
                self.path = self.densify_path(self.path)
            except:
                pass
            if self.path:
                self.get_logger().info(f"Path planned: {len(self.path)} points : {self.path}")
                self.path_index = 0
                self.publish_path_rviz()
            else:
                self.get_logger().warn("No path found!")

    # ================= POINT CLOUD =================
    def pc_cb(self, msg):
    #     self.get_logger().info(
    # f"PC fields: {[f.name for f in msg.fields]}"
# )
        self.min_obstacle_dist = float('inf')
        fmt = "fff"
        step = msg.point_step
        for i in range(0, len(msg.data), step):
            x, y, z = struct.unpack_from(fmt, msg.data, i)
            if x < 0.1: continue
            angle = math.atan2(y, x)
            if abs(angle) > self.FRONT_ANGLE: continue
            dist = math.sqrt(x*x + y*y)
            self.min_obstacle_dist = min(self.min_obstacle_dist, dist)
            
    # ================= TF =================
    def get_robot_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.robot_frame, rclpy.time.Time())
            x = tf.transform.translation.x
            y = tf.transform.translation.y
            q = tf.transform.rotation
            yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
            return x, y, yaw
        except:
            return None

    # ================= CONTROL LOOP =================
    def control_loop(self):
        if self.goal is None or not self.path:
            self.publish_cmd(0.0, 0.0)
            return

        pose = self.get_robot_pose()
        if pose is None:
            self.publish_cmd(0.0, 0.0)
            return

        rx, ry, yaw = pose
        # self.get_logger().info(f"{self.min_obstacle_dist}")
        if self.min_obstacle_dist < self.STOP_DIST:
            self.get_logger().warn("Obstacle ahead — stopping")
            self.publish_cmd(0.0, 0.0)
            return

        if self.path_index >= len(self.path):
            self.get_logger().info("Goal reached → STOP")
            self.publish_cmd(0.0, 0.0)
            self.goal = None
            self.state = "IDLE"
            return

        gx, gy = self.path[self.path_index]
        wx, wy = self.grid_to_world(gx, gy)
        dx = wx - rx
        dy = wy - ry
        dist = math.hypot(dx, dy)
        yaw_goal = math.atan2(dy, dx)

        # if self.goal_flag == False:
        #     self.const_goal = yaw_goal

        yaw_err = self.normalize(yaw_goal - yaw)
        self.get_logger().info(f"Yaw goal: {yaw_goal} | Curr Yaw: {yaw} | Yaw Error: {yaw_err} | Const: {self.const_goal}")
        self.get_logger().info(f"{yaw_goal:.2f} - {yaw:.2f} = {(yaw_goal - yaw):.2f}")
        # ---------- ROTATE or MOVE EXCLUSIVE ----------
        if self.state == "ROTATE":
            # self.goal_flag = True
            if abs(yaw_err) > self.YAW_TOL:
                w = self.MAX_W * math.copysign(1.0, yaw_err)
                self.publish_cmd(0.0, w)
                self.last_rotate_time = time.time()
            else:
                self.state = "MOVE"


        elif self.state == "MOVE":
            self.goal_flag = False
            # wait 0.5s after rotation


            if dist > self.GOAL_DIST:
                self.publish_cmd(self.MAX_FWD, 0.0)
            else:
                self.path_index += 1
                self.state = "ROTATE"

    # ================= PUBLISH CMD =================
    def publish_cmd(self, forward, w):
        t = Twist()
        t.linear.x = forward
        t.linear.y = 0.0
        t.angular.z = w
        self.cmd_pub.publish(t)

    def normalize(self,angle):
        return -math.atan2(math.sin(angle), math.cos(angle))


    # ================= WORLD <-> GRID =================
    def world_to_grid(self, x, y):
        gx = int((x - self.origin_x)/self.resolution)
        gy = int((y - self.origin_y)/self.resolution)
        gy = self.grid.shape[0]-1 - gy
        return gx, gy

    def grid_to_world(self, gx, gy):
        y = self.grid.shape[0]-1 - gy
        wx = gx * self.resolution + self.origin_x
        wy = y * self.resolution + self.origin_y
        return wx, wy

    # ================= A* =================
    def is_free(self, x, y):
        if 0 <= x < self.grid.shape[1] and 0 <= y < self.grid.shape[0]:
            return self.grid[y, x] == 0
        return False
    def densify_path(self, path, step=2):
        dense = []
        for i in range(len(path) - 1):
            x0, y0 = path[i]
            x1, y1 = path[i + 1]
            dist = max(abs(x1 - x0), abs(y1 - y0))
            n = max(1, dist // step)

            for k in range(n):
                t = k / n
                x = int(x0 + t * (x1 - x0))
                y = int(y0 + t * (y1 - y0))
                dense.append((x, y))

        dense.append(path[-1])
        return dense
    # def is_free(self, x, y):
    #     return self.grid[y, x] == 0
    def line_is_free(self, p1, p2):
        x0, y0 = p1
        x1, y1 = p2

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            if not self.is_free(x0, y0):
                return False
            if (x0, y0) == (x1, y1):
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
    def smooth_path(self, path):
            try:
                if len(path) < 3:
                    return path

                smoothed = [path[0]]
                i = 0

                while i < len(path) - 1:
                    j = len(path) - 1
                    while j > i + 1:
                        if self.line_is_free(path[i], path[j]):
                            break
                        j -= 1
                    smoothed.append(path[j])
                    i = j

                return smoothed
            except:
                self.get_logger().info("smooth_path Error")
    def astar(self, start, goal):
        if not self.is_free(*start) or not self.is_free(*goal):
            self.get_logger().warn("Start/goal inside obstacle")
            return None

        open_set = []
        heapq.heappush(open_set, (0, start, [start]))
        visited = set()
        while open_set:
            cost, current, path = heapq.heappop(open_set)
            if current in visited:
                continue
            visited.add(current)
            if current == goal:
                return path
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                nx, ny = current[0]+dx, current[1]+dy
                if self.is_free(nx, ny) and (nx, ny) not in visited:
                    new_cost = cost + 1
                    priority = new_cost + abs(nx-goal[0])+abs(ny-goal[1])
                    heapq.heappush(open_set, (priority, (nx, ny), path+[ (nx,ny) ]))
        return None

    # ================= RVIZ PATH =================
    def publish_path_rviz(self):
        if not self.path:
            return
        path_msg = Path()
        path_msg.header.frame_id = self.map_frame
        for gx, gy in self.path:
            wx, wy = self.grid_to_world(gx, gy)
            pose = PoseStamped()
            pose.pose.position.x = wx
            pose.pose.position.y = wy
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.path_pub.publish(path_msg)

    # ================= OPENCV VIS =================
    def visualize_loop(self):
        display = self.map_display.copy()
        # Draw path
        if self.path:
            for i in range(len(self.path)-1):
                cv2.line(display, self.path[i], self.path[i+1], (255,0,0), 2)
        # Draw robot
        pose = self.get_robot_pose()
        if pose:
            rx, ry, _ = pose
            gx, gy = self.world_to_grid(rx, ry)
            cv2.circle(display, (gx, gy), 6, (0,0,255), -1)
        # Draw goal
        if self.goal:
            gx, gy = self.world_to_grid(self.goal.x, self.goal.y)
            cv2.circle(display, (gx, gy), 6, (0,255,0), -1)
        cv2.imshow("A* Path", display)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = AutonomousNavigator()
    rclpy.spin(node)
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == "__main__":
    main()