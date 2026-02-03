#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32MultiArray
import sys
import os

# Add the drivers directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'drivers'))

from roboclaw_3 import Roboclaw
import time


class MecanumDriverNode(Node):
    def __init__(self):
        super().__init__('mecanum_driver')

        self.declare_parameter('port', '/dev/dc_motor')
        self.declare_parameter('baud', 57600)
        self.declare_parameter('address', 0x80)
        self.declare_parameter('speed', 1600)
        self.declare_parameter('turn_speed', 600)
        self.declare_parameter('cmd_timeout', 0.1)

        port = self.get_parameter('port').value
        baud = self.get_parameter('baud').value
        self.address = self.get_parameter('address').value
        self.speed = float(self.get_parameter('speed').value)
        self.turn_speed = float(self.get_parameter('turn_speed').value)
        self.cmd_timeout = self.get_parameter('cmd_timeout').value

        # Keep your original wheel directions
        self.fl_dir = -1
        self.fr_dir = -1
        self.rl_dir = -1
        self.rr_dir = -1

        self.rc = Roboclaw(port, baud)
        self.rc.Open()

        self.create_subscription(Twist, 'cmd_vel', self.cmd_vel_callback, 10)
        self.motor_pub = self.create_publisher(Float32MultiArray, 'motor_speeds', 1)

        self.last_cmd_time = time.time()
        self.create_timer(0.05, self.watchdog_callback)

        self.get_logger().info("Mecanum driver ready")

    # ================= CMD VEL =================
    def cmd_vel_callback(self, msg):
        vx = float(msg.linear.y)   # strafe
        vy = float(msg.linear.x)   # forward
        wz = float(msg.angular.z)  # turn

        # Clamp inputs
        vx = max(-1.0, min(1.0, vx))
        vy = max(-1.0, min(1.0, vy))
        wz = max(-1.0, min(1.0, wz))

        self.mecanum_drive(vx, vy, wz)
        self.last_cmd_time = time.time()

    # ================= MECANUM DRIVE =================
    def mecanum_drive(self, vx, vy, wz):
        vx *= self.speed
        vy *= self.speed
        wz *= self.turn_speed  # slower turning

        fl = vy + vx + wz
        fr = vy - vx - wz
        rl = vy - vx + wz
        rr = vy + vx - wz

        max_mag = max(abs(fl), abs(fr), abs(rl), abs(rr), self.speed)
        if max_mag > self.speed:
            scale = self.speed / max_mag
            fl *= scale
            fr *= scale
            rl *= scale
            rr *= scale

        fl = int(fl)
        fr = int(fr)
        rl = int(rl)
        rr = int(rr)

        try:
            self.rc.SpeedM1(self.address,     self.fl_dir * rl)
            self.rc.SpeedM1(self.address + 1, self.rl_dir * rr)
            self.rc.SpeedM2(self.address,     self.fr_dir * fl)
            self.rc.SpeedM2(self.address + 1, self.rr_dir * fr)

            msg = Float32MultiArray()
            msg.data = [float(fl), float(fr), float(rl), float(rr)]
            self.motor_pub.publish(msg)

        except Exception as e:
            self.get_logger().error(f'Motor command failed: {e}')

    # ================= SAFETY =================
    def watchdog_callback(self):
        if time.time() - self.last_cmd_time > self.cmd_timeout:
            self.stop_motors()

    def stop_motors(self):
        self.rc.SpeedM1(self.address, 0)
        self.rc.SpeedM2(self.address, 0)
        self.rc.SpeedM1(self.address + 1, 0)
        self.rc.SpeedM2(self.address + 1, 0)



def main(args=None):
    rclpy.init(args=args)
    node = MecanumDriverNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
