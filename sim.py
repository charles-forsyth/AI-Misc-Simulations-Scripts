import tkinter as tk
from tkinter import ttk
import random
import math
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# GLOBALS
ALPHA = 0.1    # Learning rate
GAMMA = 0.9    # Discount factor
ARRIVAL_RATE = 0.1

class HPCEnv:
    """
    HPC environment with:
    - cluster of nodes
    - job queue
    - Q-table for RL
    - parameters: # nodes, node CPUs, GPUs, job time ranges, etc.
    """
    def __init__(self, num_nodes, max_jobs, node_cpus, node_gpus,
                 min_job_time, max_job_time, min_job_cpus, max_job_cpus,
                 min_job_gpus, max_job_gpus):

        self.num_nodes = num_nodes
        self.max_jobs = max_jobs
        self.node_cpus = node_cpus
        self.node_gpus = node_gpus
        self.min_job_time = min_job_time
        self.max_job_time = max_job_time
        self.min_job_cpus = min_job_cpus
        self.max_job_cpus = max_job_cpus
        self.min_job_gpus = min_job_gpus
        self.max_job_gpus = max_job_gpus

        self.reset()

    def reset(self):
        self.cluster = [
            {
                "busy": False,
                "remainingTime": 0,
                "jobId": None,
                "cpusFree": self.node_cpus,
                "gpusFree": self.node_gpus
            } for _ in range(self.num_nodes)
        ]
        self.jobQueue = []
        self.timeStep = 0
        self.completedJobs = 0
        self.totalWaitAccum = 0
        self.stateVisits = {}

    def generate_job(self):
        job_time = random.randint(self.min_job_time, self.max_job_time)
        job_cpus = random.randint(self.min_job_cpus, self.max_job_cpus)
        job_gpus = random.randint(self.min_job_gpus, self.max_job_gpus)
        return {
            "id": "J" + str(random.randint(1, 999999)),
            "timeRequired": job_time,
            "cpusRequired": job_cpus,
            "gpusRequired": job_gpus,
            "wait": 0
        }

    def step(self, qTable, epsilon):
        # Possibly generate a new job
        if random.random() < ARRIVAL_RATE and len(self.jobQueue) < self.max_jobs:
            self.jobQueue.append(self.generate_job())

        # Update cluster
        for node in self.cluster:
            if node["busy"]:
                node["remainingTime"] -= 1
                if node["remainingTime"] <= 0:
                    node["busy"] = False
                    node["jobId"] = None
                    node["cpusFree"] = self.node_cpus
                    node["gpusFree"] = self.node_gpus
                    self.completedJobs += 1

        # Increase wait for jobs in queue
        for job in self.jobQueue:
            job["wait"] += 1

        # Q-learning
        oldState = self.get_state()
        action = self.choose_action(oldState, qTable, epsilon)

        # Apply action
        self.apply_action(action)

        # Compute reward
        done = (self.completedJobs >= self.max_jobs)
        reward = self.compute_reward(done)
        newState = None if done else self.get_state()

        # Q-table update
        self.update_q_table(qTable, oldState, action, reward, newState)

        self.timeStep += 1
        return done

    def get_state(self):
        busyCount = sum(1 for c in self.cluster if c["busy"])
        return f"{busyCount}|{len(self.jobQueue)}"

    def choose_action(self, state, qTable, epsilon):
        if state not in qTable:
            qTable[state] = {"none": 0, "schedule": 0}
        # Epsilon-greedy
        if random.random() < epsilon:
            return random.choice(["none", "schedule"])
        else:
            valNone = qTable[state]["none"]
            valSched = qTable[state]["schedule"]
            return "schedule" if valSched > valNone else "none"

    def apply_action(self, action):
        if action == "none":
            return
        # 'schedule' action tries to schedule the first job if a free node is available
        if self.jobQueue:
            for node in self.cluster:
                if not node["busy"]:
                    firstJob = self.jobQueue[0]
                    if (firstJob["cpusRequired"] <= node["cpusFree"] and
                        firstJob["gpusRequired"] <= node["gpusFree"]):
                        node["busy"] = True
                        node["remainingTime"] = firstJob["timeRequired"]
                        node["jobId"] = firstJob["id"]
                        node["cpusFree"] -= firstJob["cpusRequired"]
                        node["gpusFree"] -= firstJob["gpusRequired"]
                        self.jobQueue.pop(0)
                        break

    def compute_reward(self, done):
        # Positive reward if done quickly, negative for large queue
        if done:
            # e.g., a bonus minus time penalty
            return 50 - (self.timeStep * 0.1)
        else:
            return -0.01 * len(self.jobQueue)

    def update_q_table(self, qTable, oldState, action, reward, newState):
        if oldState not in qTable:
            qTable[oldState] = {"none": 0, "schedule": 0}
        oldQ = qTable[oldState][action]

        if newState is None:
            bestNext = 0
        else:
            if newState not in qTable:
                qTable[newState] = {"none": 0, "schedule": 0}
            bestNext = max(qTable[newState]["none"], qTable[newState]["schedule"])

        newQ = oldQ + ALPHA * (reward + GAMMA * bestNext - oldQ)
        qTable[oldState][action] = newQ


class HPCGuiApp:
    """
    Main application using Tkinter for HPC RL simulation with Matplotlib charts.
    """
    def __init__(self, root):
        self.root = root
        self.root.title("HPC Scheduler RL (Python GUI)")
        self.qTable = {}
        self.epsilon = 0.3
        self.episodes = 100
        self.paused = True
        self.currentEpisode = 0

        # GUI controls frame
        self.controlFrame = tk.Frame(root, bd=2, relief=tk.RAISED)
        self.controlFrame.pack(side=tk.LEFT, fill=tk.Y)

        # Parameter inputs
        tk.Label(self.controlFrame, text="Nodes").grid(row=0, column=0, sticky="w")
        self.numNodesVar = tk.IntVar(value=4)
        tk.Entry(self.controlFrame, textvariable=self.numNodesVar, width=5).grid(row=0, column=1)

        tk.Label(self.controlFrame, text="Max Jobs").grid(row=1, column=0, sticky="w")
        self.maxJobsVar = tk.IntVar(value=20)
        tk.Entry(self.controlFrame, textvariable=self.maxJobsVar, width=5).grid(row=1, column=1)

        tk.Label(self.controlFrame, text="Episodes").grid(row=2, column=0, sticky="w")
        self.episodesVar = tk.IntVar(value=100)
        tk.Entry(self.controlFrame, textvariable=self.episodesVar, width=5).grid(row=2, column=1)

        tk.Label(self.controlFrame, text="Node CPU").grid(row=3, column=0, sticky="w")
        self.nodeCpusVar = tk.IntVar(value=4)
        tk.Entry(self.controlFrame, textvariable=self.nodeCpusVar, width=5).grid(row=3, column=1)

        tk.Label(self.controlFrame, text="Node GPU").grid(row=4, column=0, sticky="w")
        self.nodeGpusVar = tk.IntVar(value=0)
        tk.Entry(self.controlFrame, textvariable=self.nodeGpusVar, width=5).grid(row=4, column=1)

        tk.Label(self.controlFrame, text="Min Job Time").grid(row=5, column=0, sticky="w")
        self.minTimeVar = tk.IntVar(value=5)
        tk.Entry(self.controlFrame, textvariable=self.minTimeVar, width=5).grid(row=5, column=1)

        tk.Label(self.controlFrame, text="Max Job Time").grid(row=6, column=0, sticky="w")
        self.maxTimeVar = tk.IntVar(value=20)
        tk.Entry(self.controlFrame, textvariable=self.maxTimeVar, width=5).grid(row=6, column=1)

        tk.Label(self.controlFrame, text="Min Job CPUs").grid(row=7, column=0, sticky="w")
        self.minJobCPUVar = tk.IntVar(value=1)
        tk.Entry(self.controlFrame, textvariable=self.minJobCPUVar, width=5).grid(row=7, column=1)

        tk.Label(self.controlFrame, text="Max Job CPUs").grid(row=8, column=0, sticky="w")
        self.maxJobCPUVar = tk.IntVar(value=2)
        tk.Entry(self.controlFrame, textvariable=self.maxJobCPUVar, width=5).grid(row=8, column=1)

        tk.Label(self.controlFrame, text="Min Job GPUs").grid(row=9, column=0, sticky="w")
        self.minJobGPUVar = tk.IntVar(value=0)
        tk.Entry(self.controlFrame, textvariable=self.minJobGPUVar, width=5).grid(row=9, column=1)

        tk.Label(self.controlFrame, text="Max Job GPUs").grid(row=10, column=0, sticky="w")
        self.maxJobGPUVar = tk.IntVar(value=1)
        tk.Entry(self.controlFrame, textvariable=self.maxJobGPUVar, width=5).grid(row=10, column=1)

        # Buttons
        tk.Button(self.controlFrame, text="Start", command=self.start_sim).grid(row=11, column=0, sticky="ew")
        tk.Button(self.controlFrame, text="Pause", command=self.pause_sim).grid(row=11, column=1, sticky="ew")
        tk.Button(self.controlFrame, text="Reset", command=self.reset_sim).grid(row=12, column=0, columnspan=2, sticky="ew")

        self.statsLabel = tk.Label(self.controlFrame, text="Stats")
        self.statsLabel.grid(row=13, column=0, columnspan=2, sticky="w")

        # Charts using Matplotlib
        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax1 = self.fig.add_subplot(131)
        self.ax2 = self.fig.add_subplot(132)
        self.ax3 = self.fig.add_subplot(133)
        self.ax1.set_title("Queue Size")
        self.ax2.set_title("Avg Wait")
        self.ax3.set_title("CPU Usage %")

        self.queue_vals = []
        self.wait_vals = []
        self.usage_vals = []
        self.x_vals = []

        self.ax1.plot(self.x_vals, self.queue_vals, label="Queue")
        self.ax2.plot(self.x_vals, self.wait_vals, label="Wait", color="green")
        self.ax3.plot(self.x_vals, self.usage_vals, label="Usage", color="red")

        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.env = None

    def start_sim(self):
        self.paused = False
        if self.currentEpisode >= self.episodesVar.get():
            self.currentEpisode = 0
        self.run_sim()

    def pause_sim(self):
        self.paused = True

    def reset_sim(self):
        self.paused = True
        self.currentEpisode = 0
        self.init_env()
        self.statsLabel.config(text="Stats reset.")
        self.x_vals.clear()
        self.queue_vals.clear()
        self.wait_vals.clear()
        self.usage_vals.clear()
        self.update_plots()

    def init_env(self):
        self.numNodes = self.numNodesVar.get()
        self.maxJobs = self.maxJobsVar.get()
        self.episodes = self.episodesVar.get()
        self.nodeCpus = self.nodeCpusVar.get()
        self.nodeGpus = self.nodeGpusVar.get()
        self.minJobT = self.minTimeVar.get()
        self.maxJobT = self.maxTimeVar.get()
        self.minJobCpu = self.minJobCPUVar.get()
        self.maxJobCpu = self.maxJobCPUVar.get()
        self.minJobGpu = self.minJobGPUVar.get()
        self.maxJobGpu = self.maxJobGPUVar.get()
        self.env = HPCEnv(
            num_nodes=self.numNodes,
            max_jobs=self.maxJobs,
            node_cpus=self.nodeCpus,
            node_gpus=self.nodeGpus,
            min_job_time=self.minJobT,
            max_job_time=self.maxJobT,
            min_job_cpus=self.minJobCpu,
            max_job_cpus=self.maxJobCpu,
            min_job_gpus=self.minJobGpu,
            max_job_gpus=self.maxJobGpu
        )
        self.qTable.clear()
        self.epsilon = 0.3

    def run_sim(self):
        if not self.env:
            self.init_env()

        if self.paused or self.currentEpisode >= self.episodes:
            return

        done = self.env.step(self.qTable, self.epsilon)
        self.record_metrics()

        if done:
            self.currentEpisode += 1
            self.env.reset()

        # If all episodes done, reduce epsilon
        if self.currentEpisode >= self.episodes:
            self.epsilon = 0

        self.update_stats()
        self.update_plots()

        # Schedule next step
        if not self.paused:
            self.root.after(50, self.run_sim)

    def record_metrics(self):
        # Queue length
        qLen = len(self.env.jobQueue)
        self.queue_vals.append(qLen)

        # CPU usage
        usageCount = 0
        for c in self.env.cluster:
            if c["busy"]:
                used = self.nodeCpus - c["cpusFree"]
                usageCount += used
        usagePercent = (usageCount / (self.numNodes * self.nodeCpus)) * 100
        self.usage_vals.append(usagePercent)

        # Approx avg wait
        # We'll track total wait for all jobs in queue
        totalW = sum(j["wait"] for j in self.env.jobQueue)
        # Then approximate an average
        if qLen > 0:
            avgWait = totalW / qLen
        else:
            avgWait = 0
        self.wait_vals.append(avgWait)

        # X-axis
        self.x_vals.append(self.env.timeStep)

    def update_plots(self):
        self.ax1.clear()
        self.ax2.clear()
        self.ax3.clear()

        self.ax1.set_title("Queue Size")
        self.ax2.set_title("Avg Wait")
        self.ax3.set_title("CPU Usage %")

        self.ax1.plot(self.x_vals, self.queue_vals, label="Queue")
        self.ax2.plot(self.x_vals, self.wait_vals, label="Wait", color="green")
        self.ax3.plot(self.x_vals, self.usage_vals, label="Usage", color="red")

        self.ax1.set_xlabel("Time")
        self.ax2.set_xlabel("Time")
        self.ax3.set_xlabel("Time")

        self.ax1.set_ylabel("Queue Len")
        self.ax2.set_ylabel("Wait (approx)")
        self.ax3.set_ylabel("Usage %")

        self.canvas.draw()

    def update_stats(self):
        msg = (
            f"Episode: {self.currentEpisode}  "
            f"Time: {self.env.timeStep}  "
            f"Queue: {len(self.env.jobQueue)}  "
            f"Done: {self.env.completedJobs}"
        )
        self.statsLabel.config(text=msg)

def main():
    root = tk.Tk()
    app = HPCGuiApp(root)
    app.reset_sim()
    root.mainloop()

if __name__ == "__main__":
    main()

