import pygame
import random
import cv2
import tensorflow as tf
import numpy as np

pygame.init()

# Screen settings
width, height = 600, 400
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("CNN Gesture Snake")

# Colors
bg_color = (18, 18, 18)
snake_color = (0, 255, 100)
food_color = (255, 50, 50)
text_color = (255, 255, 255)

clock = pygame.time.Clock()
snake_block = 10
snake_speed = 6

font = pygame.font.SysFont("arial", 24)

# Load trained CNN model
model = tf.keras.models.load_model("sign_digit_model.h5")

# Webcam
cap = cv2.VideoCapture(0)


def predict_gesture(frame):
    h, w, _ = frame.shape

    # Center square crop
    size = 300
    start_x = w // 2 - size // 2
    start_y = h // 2 - size // 2

    roi = frame[start_y:start_y + size, start_x:start_x + size]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(gray, (64, 64))
    img = img.astype("float32") / 255.0
    img = img.reshape(1, 64, 64, 1)

    preds = model.predict(img, verbose=0)
    label = np.argmax(preds)

    return label, start_x, start_y, size


def show_text(text, x, y):
    render = font.render(text, True, text_color)
    screen.blit(render, (x, y))


def gameLoop():
    x1 = width / 2
    y1 = height / 2
    x1_change = 0
    y1_change = 0

    snake_List = []
    Length_of_snake = 1
    score = 0

    foodx = round(random.randrange(0, width - snake_block) / 10.0) * 10.0
    foody = round(random.randrange(0, height - snake_block) / 10.0) * 10.0

    game_over = False

    while not game_over:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                game_over = True

        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)

        label, start_x, start_y, size = predict_gesture(frame)

        # Draw ROI box
        cv2.rectangle(frame,
                      (start_x, start_y),
                      (start_x + size, start_y + size),
                      (0, 255, 0), 2)

        # Map digits to direction
        if label == 1:
            x1_change = 0
            y1_change = -snake_block
        elif label == 2:
            x1_change = snake_block
            y1_change = 0
        elif label == 3:
            x1_change = -snake_block
            y1_change = 0
        elif label == 4:
            x1_change = 0
            y1_change = snake_block
        elif label == 0:
            x1_change = 0
            y1_change = 0

        x1 += x1_change
        y1 += y1_change

        if x1 >= width or x1 < 0 or y1 >= height or y1 < 0:
            game_over = True

        screen.fill(bg_color)

        pygame.draw.rect(screen, food_color,
                         [foodx, foody, snake_block, snake_block])

        snake_Head = [x1, y1]
        snake_List.append(snake_Head)

        if len(snake_List) > Length_of_snake:
            del snake_List[0]

        for x in snake_List[:-1]:
            if x == snake_Head:
                game_over = True

        for block in snake_List:
            pygame.draw.rect(screen, snake_color,
                             [block[0], block[1], snake_block, snake_block])

        if x1 == foodx and y1 == foody:
            foodx = round(random.randrange(0, width - snake_block) / 10.0) * 10.0
            foody = round(random.randrange(0, height - snake_block) / 10.0) * 10.0
            Length_of_snake += 1
            score += 1

        show_text(f"Score: {score}", 10, 10)

        cv2.putText(frame, f"Predicted: {label}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        cv2.imshow("Webcam - Put Hand Inside Box", frame)

        pygame.display.update()
        clock.tick(snake_speed)

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()
    quit()


gameLoop()