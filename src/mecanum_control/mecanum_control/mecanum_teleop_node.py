#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from pynput import keyboard
import threading

class MecanumTeleopNode(Node):
    def __init__(self):
        super().__init__('mecanum_teleop')
        
        # Publisher for velocity commands
        self.vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        
        # Parameters
        self.declare_parameter('speed', 3000.0)
        self.declare_parameter('turn_speed', 1200.0)
        
        self.speed = self.get_parameter('speed').value
        self.turn_speed = self.get_parameter('turn_speed').value
        
        # State
        self.keys_pressed = set()
        self.lock = threading.Lock()
        
        # Timer for publishing velocity commands
        self.timer = self.create_timer(0.033, self.publish_velocity)  # 30 Hz
        
        # Start keyboard listener
        self.listener = keyboard.Listener(
            on_press=self.on_press,
            on_release=self.on_release
        )
        self.listener.start()
        
        self.get_logger().info('Mecanum teleop node started')
        self.get_logger().info('Controls:')
        self.get_logger().info('  Numpad 8/2/4/6: Forward/Back/Left/Right')
        self.get_logger().info('  Numpad 7/9/1/3: Diagonal movements')
        self.get_logger().info('  Numpad +/-: Rotate CW/CCW')
        self.get_logger().info('  ESC: Stop and exit')
    
    def on_press(self, key):
        try:
            with self.lock:
                self.keys_pressed.add(key.char)
        except AttributeError:
            if key == keyboard.Key.esc:
                self.get_logger().info('ESC pressed - shutting down')
                self.publish_zero_velocity()
                rclpy.shutdown()
                return False
    
    def on_release(self, key):
        try:
            with self.lock:
                self.keys_pressed.discard(key.char)
        except AttributeError:
            pass
    
    def compute_velocity(self):
        """Compute vx, vy, w from keyboard input"""
        vx = vy = w = 0.0
        
        with self.lock:
            keys = self.keys_pressed.copy()
        
        # Normalize speed to 0-1 range for Twist message
        # We'll send normalized values and let the motor controller scale them
        speed_norm = 1.0
        diag_norm = 0.707
        turn_norm = self.turn_speed / self.speed
        
        # Diagonals (constant heading)
        if '7' in keys:
            vx = -diag_norm
            vy = diag_norm
        elif '9' in keys:
            vx = diag_norm
            vy = diag_norm
        elif '1' in keys:
            vx = -diag_norm
            vy = -diag_norm
        elif '3' in keys:
            vx = diag_norm
            vy = -diag_norm
        # Cardinal directions
        elif '8' in keys:
            vy = speed_norm
        elif '2' in keys:
            vy = -speed_norm
        elif '4' in keys:
            vx = -speed_norm
        elif '6' in keys:
            vx = speed_norm
        
        # Rotation ONLY when not translating
        if vx == 0 and vy == 0:
            if '+' in keys:
                w = turn_norm
            elif '-' in keys:
                w = -turn_norm
        
        return vx, vy, w
    
    def publish_velocity(self):
        """Publish velocity command at fixed rate"""
        vx, vy, w = self.compute_velocity()
        
        twist = Twist()
        twist.linear.x = vy  # Forward/back
        twist.linear.y = vx  # Left/right (mecanum strafe)
        twist.angular.z = w  # Rotation
        
        self.vel_pub.publish(twist)
    
    def publish_zero_velocity(self):
        """Stop the robot"""
        twist = Twist()
        self.vel_pub.publish(twist)
    
    def destroy_node(self):
        self.publish_zero_velocity()
        self.listener.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MecanumTeleopNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
