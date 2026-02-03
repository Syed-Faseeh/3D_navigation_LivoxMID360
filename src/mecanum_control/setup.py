from setuptools import find_packages, setup

package_name = 'mecanum_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/mecanum_launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='orin',
    maintainer_email='orin@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'teleop_node = mecanum_control.mecanum_teleop_node:main',
            'driver_node = mecanum_control.mecanum_driver_node:main',
            'joy_node = mecanum_control.mecanum_joy_node:main',
            'tf_node = mecanum_control.tf_broadcaster:main',
            'odom_node = mecanum_control.odom_node:main',
            'planner_node = mecanum_control.planner:main',

        ],
    },
)
