from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        # TF Broadcaster (MUST start first for Nav2)
        Node(
            package='mecanum_control',
            executable='tf_node',
            name='tf_broadcaster',
            output='screen'
        ),
        
        # Motor driver
        Node(
            package='mecanum_control',
            executable='driver_node',
            name='mecanum_driver',
            output='screen',
            parameters=[{
                'port': '/dev/dc_motor',
                'baud': 57600,
                'address': 0x80,
                'speed': 3000,
                'turn_speed': 1200,
                'cmd_timeout': 0.2,
            }]
        ),
        
        # Teleop
        Node(
            package='mecanum_control',
            executable='teleop_node',
            name='mecanum_teleop',
            output='screen',
            parameters=[{
                'speed': 3000.0,
                'turn_speed': 1200.0,
            }]
        ),
    ])