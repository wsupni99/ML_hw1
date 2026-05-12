import pygame
from sklearn.svm import SVC

class Point:
    def __init__(self, x, y, color="black"):
        self.x = x
        self.y = y
        self.color = color

def main():
    points = []
    pygame.init()
    screen = pygame.display.set_mode((600, 400))
    screen.fill("white")
    svc = SVC(kernel="poly")
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == pygame.BUTTON_LEFT:
                    points.append(Point(*event.pos, "red"))
                    pygame.draw.circle(screen, "red", event.pos, 10)
                if event.button == pygame.BUTTON_RIGHT:
                    points.append(Point(*event.pos, "blue"))
                    pygame.draw.circle(screen, "blue", event.pos, 10)
                if event.button == pygame.BUTTON_MIDDLE:
                    points.append(Point(*event.pos, "green"))
                    pygame.draw.circle(screen, "green", event.pos, 10)
                    # color = svc.predict([*event.pos])[0]
                    # pygame.draw.circle(screen, color, event.pos, 10)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    svc.fit([[p.x, p.y] for p in points], [p.color for p in points])
                    for i in range(0, screen.get_width(), 3):
                        for j in range(0, screen.get_height(), 3):
                            color = svc.predict([(i,j)])[0]
                            pygame.draw.circle(screen, color, (i,j), 10)
                    # print(svc.coef_)
                    print(svc.intercept_)
        pygame.display.update()


if __name__ == "__main__":
    main()
