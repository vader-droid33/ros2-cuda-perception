# ROS 2 GPU-Accelerated Perception Tracking Node

A high-frequency robotics perception node designed for Autonomous Vehicle (AV) sensor pipelines. This package utilizes **NVIDIA CUDA cores via CuPy** to offload matrix-dense linear algebra directly to GPU memory (VRAM), processing deterministic Kalman tracking loops asynchronously.

Developed and validated inside an **Ubuntu 24.04 LTS (WSL2)** environment running **ROS 2**.

---

## 🔥 Key Technical Highlights
* **GPU Memory Pipeline:** Telemetry payload points (`geometry_msgs/Point32`) are immediately transformed into floating-point CUDA arrays (`cp.float32`), avoiding CPU bottlenecks during high-frequency tracking loops.
* **Deterministic Estimation:** Implements a Constant Velocity (CV) Kalman state space matrix loop targeting dense state transitions.
* **WSL2 Pass-Through Optimization:** Showcases functional hardware acceleration interfacing natively across Windows/WSL kernel spaces.

---

## 🚀 Environment & Prerequisites
* **OS:** Ubuntu 24.04 LTS (WSL2 Kernel)
* **Middleware:** ROS 2 (Jazzy Jalisco / Rolling)
* **Hardware Acceleration:** NVIDIA CUDA Toolkit Enabled
* **Core Libraries:** `cupy-cuda12x`, `rclpy`, `geometry_msgs`

---

## 🛠️ How It Works (Quick Start)

### 1. Build the Package
```bash
cd ~/ros2_ws
colcon build --packages-select ros2_cuda_perception
source install/setup.bash