import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point32
import cupy as cp  # Executes matrices natively on the NVIDIA GPU

class CudaTargetTracker(Node):
    def __init__(self):
        super().__init__('cuda_target_tracker')
        
        # ROS 2 Publisher & Subscriber
        self.subscription = self.create_subscription(
            Point32, 'detected_object_raw', self.detection_callback, 10)
        self.publisher_ = self.create_publisher(Point32, 'tracked_object_filtered', 10)
        
        # State Vector [x, y, vx, vy] initialized directly on GPU VRAM
        self.x_gpu = cp.zeros((4, 1), dtype=cp.float32)
        
        # State Transition Matrix (Constant Velocity Model @ ~30 FPS)
        dt = 0.033  
        self.F_gpu = cp.array([
            [1.0, 0.0,  dt, 0.0],
            [0.0, 1.0, 0.0,  dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=cp.float32)
        
        # Covariance matrices
        self.P_gpu = cp.eye(4, dtype=cp.float32) * 1.0
        self.Q_gpu = cp.eye(4, dtype=cp.float32) * 0.01  # Process Noise
        self.R_gpu = cp.eye(2, dtype=cp.float32) * 0.1   # Measurement Noise
        self.H_gpu = cp.array([[1.0, 0.0, 0.0, 0.0],
                               [0.0, 1.0, 0.0, 0.0]], dtype=cp.float32)

        self.get_logger().info('--- GPU-Accelerated Tracker Node Started ---')

    def detection_callback(self, msg: Point32):
        # 1. Transfer incoming raw CPU telemetry directly to GPU VRAM
        z_gpu = cp.array([[msg.x], [msg.y]], dtype=cp.float32)
        
        # 2. Kalman Filter Predict Step via CUDA
        self.x_gpu = cp.matmul(self.F_gpu, self.x_gpu)
        self.P_gpu = cp.matmul(cp.matmul(self.F_gpu, self.P_gpu), self.F_gpu.T) + self.Q_gpu
        
        # 3. Kalman Filter Update Step via CUDA
        y_residual = z_gpu - cp.matmul(self.H_gpu, self.x_gpu)
        S = cp.matmul(cp.matmul(self.H_gpu, self.P_gpu), self.H_gpu.T) + self.R_gpu
        K = cp.matmul(cp.matmul(self.P_gpu, self.H_gpu.T), cp.linalg.inv(S)) # Matrix inversion on GPU
        
        self.x_gpu = self.x_gpu + cp.matmul(K, y_residual)
        self.P_gpu = cp.matmul((cp.eye(4) - cp.matmul(K, self.H_gpu)), self.P_gpu)
        
        # 4. Pull ONLY final results back to CPU for publishing
        filtered_x = float(self.x_gpu[0][0])
        filtered_y = float(self.x_gpu[1][0])
        
        # Publish Filtered Telemetry
        filtered_msg = Point32()
        filtered_msg.x = filtered_x
        filtered_msg.y = filtered_y
        self.publisher_.publish(filtered_msg)
        
        self.get_logger().info(f"GPU Tracked Pose -> X: {filtered_x:.2f} Y: {filtered_y:.2f}")

def main(args=None):
    rclpy.init(args=args)
    node = CudaTargetTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()