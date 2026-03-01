import pygame
import random
import cv2
import mediapipe as mp
import joblib
from collections import deque

# Initialize pygame
pygame.init()

# Screen settings
width, height = 600, 400
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("ML Gesture Controlled Snake")

# Colors
green = (0, 200, 0)
red = (200, 0, 0)
black = (0, 0, 0)

clock = pygame.time.Clock()
snake_block = 10
snake_speed = 6   # Reduced speed for stability

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# Load trained ML model
model = joblib.load("gesture_model.pkl")

# Prediction smoothing
prediction_history = deque(maxlen=5)
frame_counter = 0


def get_gesture_direction():
    global frame_counter

    success, img = cap.read()
    if not success:
        return None

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    frame_counter += 1

    direction = None

    # Predict only every 3rd frame (reduces CPU load)
    if results.multi_hand_landmarks and frame_counter % 3 == 0:
        for handLms in results.multi_hand_landmarks:
            row = []
            for lm in handLms.landmark:
                row.extend([lm.x, lm.y, lm.z])

            prediction = model.predict([row])[0]
            prediction_history.append(prediction)

            if len(prediction_history) == 5:
                final_prediction = max(set(prediction_history),
                                       key=prediction_history.count)
            else:
                final_prediction = prediction

            gesture_map = {
                0: "STOP",
                1: "UP",
                2: "RIGHT",
                3: "LEFT",
                4: "DOWN"
            }

            direction = gesture_map.get(final_prediction)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            cv2.putText(img, f"Gesture: {direction}",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)

    cv2.imshow("Webcam Gesture Control", img)
    cv2.waitKey(1)

    return direction


def draw_snake(snake_list):
    for x in snake_list:
        pygame.draw.rect(screen, green,
                         [x[0], x[1], snake_block, snake_block])


def gameLoop():
    game_over = False

    x1 = width / 2
    y1 = height / 2
    x1_change = 0
    y1_change = 0

    snake_List = []
    Length_of_snake = 1

    foodx = round(random.randrange(0, width - snake_block) / 10.0) * 10.0
    foody = round(random.randrange(0, height - snake_block) / 10.0) * 10.0

    while not game_over:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                game_over = True

        dir = get_gesture_direction()

        if dir == "LEFT":
            x1_change = -snake_block
            y1_change = 0
        elif dir == "RIGHT":
            x1_change = snake_block
            y1_change = 0
        elif dir == "UP":
            y1_change = -snake_block
            x1_change = 0
        elif dir == "DOWN":
            y1_change = snake_block
            x1_change = 0
        elif dir == "STOP":
            x1_change = 0
            y1_change = 0

        # Boundary collision
        if x1 >= width or x1 < 0 or y1 >= height or y1 < 0:
            game_over = True

        x1 += x1_change
        y1 += y1_change

        screen.fill(black)
        pygame.draw.rect(screen, red,
                         [foodx, foody, snake_block, snake_block])

        snake_Head = [x1, y1]
        snake_List.append(snake_Head)

        if len(snake_List) > Length_of_snake:
            del snake_List[0]

        # Self collision
        for x in snake_List[:-1]:
            if x == snake_Head:
                game_over = True

        draw_snake(snake_List)
        pygame.display.update()

        # Food collision
        if x1 == foodx and y1 == foody:
            foodx = round(random.randrange(0, width - snake_block) / 10.0) * 10.0
            foody = round(random.randrange(0, height - snake_block) / 10.0) * 10.0
            Length_of_snake += 1

        clock.tick(snake_speed)

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()
    quit()


gameLoop()