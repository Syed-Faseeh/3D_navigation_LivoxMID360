#!/usr/bin/env python3
import rclpy
import threading
import math
import yaml
import numpy as np
import cv2
import time

from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from livox_ros_driver2.msg import CustomMsg
from tf2_ros import Buffer, TransformListener
from PIL import Image
from heapq import heappush, heappop
from scipy.ndimage import binary_dilation


class MecanumNav(Node):
    def __init__(self):
        super().__init__('mecanum_nav')

        self.min_height = 0.05
        self.max_height = 1.2
        self.fov_angle = math.radians(60)
        self.max_dist = 3.0

        self.robot_radius = 0.25
        self.map_yaml = "map.yaml"
        self.map_frame = 'map'
        self.robot_frame = 'body'
        self.last_plan_time = 0.0
        self.replan_lookahead = 10

        self.is_planning = False
        self.plan_start_time = 0.0
        self.plan_timeout = 5.0

        self.robot_x = None
        self.robot_y = None
        self.robot_yaw = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.load_map()

        self.path = []
        self.path_index = 0
        self.goal = None

        self.create_subscription(PoseStamped, '/goal_pose', self.goal_cb, 10)
        self.create_subscription(CustomMsg, '/livox/lidar', self.pc_cb, 5)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/path', 1)

        self.create_timer(0.01, self.update_pose_fast)
        self.create_timer(0.01, self.control_loop)
        self.create_timer(0.5, self.planning_watchdog)

        threading.Thread(target=self.visualize_thread, daemon=True).start()

    def planning_watchdog(self):
        if self.is_planning and (time.time() - self.plan_start_time > self.plan_timeout):
            self.get_logger().error("🛑 Planning timeout! Resetting planner state.")
            self.is_planning = False
            self.path = []
            self.path_index = 0

    def update_pose_fast(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.robot_frame, rclpy.time.Time())
            self.robot_x = tf.transform.translation.x
            self.robot_y = tf.transform.translation.y
            q = tf.transform.rotation
            self.robot_yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        except:
            pass

    def load_map(self):
        with open(self.map_yaml, 'r') as f:
            data = yaml.safe_load(f)

        self.resolution = data['resolution']
        self.origin = data['origin']
        img = np.array(Image.open(data['image']).convert('L'))

        self.static_grid = (img < 200).astype(np.uint8)

        inflate = int(self.robot_radius / self.resolution)
        self.static_grid = binary_dilation(self.static_grid, iterations=inflate).astype(np.uint8)

        self.dynamic_decay = np.zeros_like(self.static_grid, dtype=np.uint8)
        self.height, self.width = self.static_grid.shape
        self.map_display = cv2.cvtColor(self.static_grid * 255, cv2.COLOR_GRAY2BGR)

    def world_to_grid(self, x, y):
        gx = int((x - self.origin[0]) / self.resolution)
        gy = self.height - 1 - int((y - self.origin[1]) / self.resolution)
        return gx, gy

    def grid_to_world(self, gx, gy):
        y = self.height - 1 - gy
        return gx * self.resolution + self.origin[0], y * self.resolution + self.origin[1]

    def is_free(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height and \
               self.static_grid[y, x] == 0 and self.dynamic_decay[y, x] == 0

    def astar(self, start, goal):
        open_set = [(0, start)]
        came_from = {}
        g = {start: 0}

        while open_set:
            _, current = heappop(open_set)
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                return path[::-1]

            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)]:
                nx, ny = current[0]+dx, current[1]+dy
                if not self.is_free(nx, ny): continue
                cost = g[current] + math.hypot(dx, dy)
                if (nx, ny) not in g or cost < g[(nx, ny)]:
                    g[(nx, ny)] = cost
                    f = cost + math.hypot(goal[0]-nx, goal[1]-ny)
                    heappush(open_set, (f, (nx, ny)))
                    came_from[(nx, ny)] = current
        return None

    def goal_cb(self, msg):
        if self.robot_x is None: return
        self.goal = msg.pose.position
        self.replan()

    def pc_cb(self, msg):
        np.subtract(self.dynamic_decay, 1, out=self.dynamic_decay, where=self.dynamic_decay > 0)

        if self.robot_x is None: return
        rx, ry, yaw = self.robot_x, self.robot_y, self.robot_yaw

        inflate = int(self.robot_radius / self.resolution)

        for pt in msg.points:
            x, y, z = pt.x, pt.y, pt.z
            d = math.hypot(x, y)
            a = math.atan2(y, x)
            if 0.1 < d < self.max_dist and abs(a) < self.fov_angle and self.min_height < z < self.max_height:
                mx = rx + math.cos(yaw)*x - math.sin(yaw)*y
                my = ry + math.sin(yaw)*x + math.cos(yaw)*y
                gx, gy = self.world_to_grid(mx, my)
                for dy_i in range(-inflate, inflate+1):
                    for dx_i in range(-inflate, inflate+1):
                        if dx_i*dx_i + dy_i*dy_i <= inflate*inflate:
                            ny, nx = gy + dy_i, gx + dx_i
                            if 0 <= nx < self.width and 0 <= ny < self.height:
                                self.dynamic_decay[ny, nx] = 6

    def replan(self):
        if self.robot_x is None or self.goal is None:
            return
        if self.is_planning:
            return

        self.is_planning = True
        start = self.world_to_grid(self.robot_x, self.robot_y)
        goal = self.world_to_grid(self.goal.x, self.goal.y)

        new_path = self.astar(start, goal)
        self.is_planning = False

        if new_path:
            self.path = self.densify_path(self.smooth_path(new_path))[2:]
            self.path_index = 0
            self.publish_path()
            self.get_logger().info("🔁 Path replanned")
        else:
            self.get_logger().warn("No path found — retrying...")
            self.path = []
            self.path_index = 0

    def control_loop(self):
        if self.goal is None or self.robot_x is None:
            self.publish_cmd(0.0, 0.0)
            return

        now = time.time()

        if self.path_fully_blocked():
            if now - self.last_plan_time > 1.0:
                self.last_plan_time = now
                self.replan()
            self.publish_cmd(0.0, 0.0)
            return

        if not self.path or self.path_blocked():
            if now - self.last_plan_time > 1.0:
                self.last_plan_time = now
                self.replan()
            self.publish_cmd(0.0, 0.0)
            return

        if self.path_index >= len(self.path):
            self.get_logger().info("Goal reached → STOP")
            self.publish_cmd(0.0, 0.0)
            self.goal = None
            return

        gx, gy = self.path[self.path_index]
        tx, ty = self.grid_to_world(gx, gy)

        dx = tx - self.robot_x
        dy = ty - self.robot_y
        dist = math.hypot(dx, dy)

        if dist < 0.20:
            self.path_index += 1
            

        target_yaw = math.atan2(dy, dx)
        yaw_err = math.atan2(math.sin(target_yaw - self.robot_yaw),
                             math.cos(target_yaw - self.robot_yaw))

        linear_speed = 2.0 * max(0.0, 1.0 - abs(yaw_err))
        angular_speed = max(-1.0, min(1.0, -1.2*yaw_err))
        self.publish_cmd(linear_speed, angular_speed)

    def path_blocked(self):
        end = min(len(self.path), self.path_index + self.replan_lookahead)
        for gx, gy in self.path[self.path_index:end]:
            if self.dynamic_decay[gy, gx] > 0:
                return True
        return False

    def path_fully_blocked(self):
        if not self.path:
            return True
        for gx, gy in self.path[self.path_index:]:
            if self.dynamic_decay[gy, gx] == 0:
                return False
        return True

    def densify_path(self, path, step=2):
        dense=[]
        for i in range(len(path)-1):
            x0,y0=path[i]; x1,y1=path[i+1]
            dist=max(abs(x1-x0),abs(y1-y0))
            n=max(1,dist//step)
            for k in range(n):
                t=k/n
                dense.append((int(x0+t*(x1-x0)),int(y0+t*(y1-y0))))
        dense.append(path[-1])
        return dense

    def smooth_path(self, path):
        if len(path)<3: return path
        smoothed=[path[0]]; i=0
        while i<len(path)-1:
            j=len(path)-1
            while j>i+1:
                if self.line_is_free(path[i],path[j]): break
                j-=1
            smoothed.append(path[j]); i=j
        return smoothed

    def line_is_free(self,p1,p2):
        x0,y0=p1; x1,y1=p2
        dx,dy=abs(x1-x0),abs(y1-y0)
        sx,sy=(1,-1)[x0>x1],(1,-1)[y0>y1]
        err=dx-dy
        while True:
            if not self.is_free(x0,y0): return False
            if (x0,y0)==(x1,y1): return True
            e2=2*err
            if e2>-dy: err-=dy; x0+=sx
            if e2<dx: err+=dx; y0+=sy

    def publish_cmd(self, v, w):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def publish_path(self):
        msg=Path()
        msg.header.frame_id=self.map_frame
        for gx,gy in self.path:
            p=PoseStamped()
            p.header=msg.header
            p.pose.position.x,p.pose.position.y=self.grid_to_world(gx,gy)
            msg.poses.append(p)
        self.path_pub.publish(msg)

    def visualize_thread(self):
        while rclpy.ok():
            img = self.map_display.copy()
            ys, xs = np.where(self.dynamic_decay > 0)
            img[ys, xs] = (255, 255, 255)
            cv2.imshow("Nav", img)
            cv2.waitKey(50)


def main(args=None):
    rclpy.init(args=args)
    node=MecanumNav()
    executor=MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    executor.spin()
    node.destroy_node()
    rclpy.shutdown()


if __name__=="__main__":
    main()
