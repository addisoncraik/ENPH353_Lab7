
import cv2
import gym
import math
import rospy
import roslaunch
import time
import numpy as np

from cv_bridge import CvBridge, CvBridgeError
from gym import utils, spaces
from gym_gazebo.envs import gazebo_env
from geometry_msgs.msg import Twist
from std_srvs.srv import Empty

from sensor_msgs.msg import Image
from time import sleep

from gym.utils import seeding


class Gazebo_Linefollow_Env(gazebo_env.GazeboEnv):

    def __init__(self):
        # Launch the simulation with the given launchfile name
        LAUNCH_FILE = '/home/fizzer/enph353_gym-gazebo-noetic/gym_gazebo/envs/ros_ws/src/linefollow_ros/launch/linefollow_world.launch'
        gazebo_env.GazeboEnv.__init__(self, LAUNCH_FILE)
        self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self.reset_proxy = rospy.ServiceProxy('/gazebo/reset_world',
                                              Empty)

        self.action_space = spaces.Discrete(3)  # F,L,R
        self.reward_range = (-np.inf, np.inf)
        self.episode_history = []

        self._seed()

        self.bridge = CvBridge()
        self.timeout = 0  # Used to keep track of images with no line detected


    def process_image(self, data):
        '''
            @brief Coverts data into a opencv image and displays it
            @param data : Image data from ROS

            @retval (state, done)
        '''
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            print(e)

        # cv2.imshow("raw", cv_image)

        NUM_BINS = 10
        state = [0] * NUM_BINS
        done = False

        # TODO: Analyze the cv_image and compute the state array and
        # episode termination condition.
        #
        # The state array is a list of 10 elements indicating where in the
        # image the line is:
        # i.e.
        #    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0] indicates line is on the left
        #    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0] indicates line is in the center
        #
        # The episode termination condition should be triggered when the line
        # is not detected for more than 30 frames. In this case set the done
        # variable to True.
        #
        # You can use the self.timeout variable to keep track of which frames
        # have no line detected.

        # --- Start of Processing Logic ---
        
        # Get image dimensions
        h, w, _ = cv_image.shape

        # Convert to grayscale for processing
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

        # Apply binary threshold
        _ , thresh = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY_INV)

        # Define a Region of Interest (ROI)
        roi_top = int(3 * h / 4)
        roi_img = thresh[roi_top:, :] # Slice from halfway down to the bottom

        # Find the moments (centroid) of the line in the ROI
        M = cv2.moments(roi_img)

        # --- Visualization Variables ---
        bin_width = w / NUM_BINS
        
        if M['m00'] > 0:
            # --- State Calculation ---
            # A line was detected
            # Calculate the x-coordinate of the centroid
            cx = int(M['m10'] / M['m00'])
            
            # Determine which bin the centroid belongs to
            bin_index = min(int(cx / bin_width), NUM_BINS - 1) # Clamp index from 0 to 9

            # Set the state
            state[bin_index] = 1
            
            # Reset the timeout counter because we found the line
            self.timeout = 0
            
            # --- Centroid Drawing ---
            # Draw a red circle at the centroid's x-position, 
            # but at a fixed y-position near the bottom.
            y_pos_fixed = h - 15 # 15 pixels up from the bottom
            cv2.circle(cv_image, (cx, y_pos_fixed), 10, (0, 0, 255), -1) 

        else:
            # No line was detected
            # Increment the timeout counter
            self.timeout += 1

        # Check for episode termination
        if self.timeout > 30:
            done = True
            
        # --- Visualization Drawing (happens every frame) ---

        # Draw the 9 vertical bin lines
        for i in range(1, NUM_BINS):
            x = int(i * bin_width)
            # Draw a black line from the top to the bottom of the image
            cv2.line(cv_image, (x, 0), (x, h), (0, 0, 0), 1) 

        # Draw the state text at the top of the image
        state_text = str(state)
        cv2.putText(cv_image, state_text, (10, 30), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 2) # Black text

        # Display the final visualized image
        cv2.imshow("window", cv_image)
        cv2.waitKey(1) # This is required for cv2.imshow to work

        return state, done

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action):
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/unpause_physics service call failed")

        self.episode_history.append(action)

        vel_cmd = Twist()

        if action == 0:  # FORWARD
            vel_cmd.linear.x = 0.4
            vel_cmd.angular.z = 0.0
        elif action == 1:  # LEFT
            vel_cmd.linear.x = 0.0
            vel_cmd.angular.z = 0.5
        elif action == 2:  # RIGHT
            vel_cmd.linear.x = 0.0
            vel_cmd.angular.z = -0.5

        self.vel_pub.publish(vel_cmd)

        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('/pi_camera/image_raw', Image,
                                              timeout=5)
            except:
                pass

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            # resp_pause = pause.call()
            self.pause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/pause_physics service call failed")

        state, done = self.process_image(data)

        # Set the rewards for your action
        # --- Start of New "Mixed" Reward Logic ---

        # 1. Handle the "crash" (done) state first
        if done:
            reward = -200  # Large penalty for falling off
            return state, reward, done, {}

        # 2. Handle the "lost" state (all zeros)
        # This provides a clear, consistent penalty for wiggling.
        if all(x == 0 for x in state):
            reward = -10  # Punish being lost, regardless of action
            return state, reward, done, {}

        # 3. Handle Action 0 (FORWARD)
        # Teaches the robot: "Only go forward when you are centered."
        if action == 0:
            if state[4] == 1 or state[5] == 1:
                reward = 10  # High reward for going forward when centered
            elif state[3] == 1 or state[6] == 1:
                reward = 5   # Small reward for going forward when near-center
            else:
                reward = -5  # Penalty for going forward when on the edges

        # 4. Handle Action 1 (LEFT)
        # Teaches the robot: "Turn left to fix a left deviation, 
        # but DON'T turn left if you are on the right."
        elif action == 1:
            if state[0] == 1 or state[1] == 1:
                reward = 5   # Good, you're far left and turning left
            elif state[2] == 1 or state[3] == 1:
                reward = 1   # Fine, you're near-left and turning left
            elif state[4] == 1 or state[5] == 1:
                reward = -2  # Small penalty for turning when centered
            else:
                # This means state is [6-9] (on the RIGHT)
                reward = -15 # Big penalty, you are turning the wrong way!

        # 5. Handle Action 2 (RIGHT)
        # Teaches the robot: "Turn right to fix a right deviation,
        # but DON'T turn right if you are on the left."
        elif action == 2:
            if state[8] == 1 or state[9] == 1:
                reward = 5   # Good, you're far right and turning right
            elif state[6] == 1 or state[7] == 1:
                reward = 1   # Fine, you're near-right and turning right
            elif state[4] == 1 or state[5] == 1:
                reward = -2  # Small penalty for turning when centered
            else:
                # This means state is [0-3] (on the LEFT)
                reward = -15 # Big penalty, you are turning the wrong way!
        
        return state, reward, done, {}

        # --- End of New "Mixed" Reward Logic ---

    def reset(self):

        print("Episode history: {}".format(self.episode_history))
        self.episode_history = []
        print("Resetting simulation...")
        # Resets the state of the environment and returns an initial
        # observation.
        rospy.wait_for_service('/gazebo/reset_simulation')
        try:
            # reset_proxy.call()
            self.reset_proxy()
        except (rospy.ServiceException) as e:
            print ("/gazebo/reset_simulation service call failed")

        # Unpause simulation to make observation
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            # resp_pause = pause.call()
            self.unpause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/unpause_physics service call failed")

        # read image data
        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('/pi_camera/image_raw',
                                              Image, timeout=5)
            except:
                pass

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            # resp_pause = pause.call()
            self.pause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/pause_physics service call failed")

        self.timeout = 0
        state, done = self.process_image(data)

        return state
