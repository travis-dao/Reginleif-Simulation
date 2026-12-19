import os, sys, time
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
import pygame

pygame.init()
screen = pygame.display.set_mode((400, 120))
print("pygame-ce", pygame.version.ver, "SDL", pygame.version.SDL)

joysticks = {}          # instance_id -> Joystick (keep references alive)

def open_js(index):
    js = pygame.joystick.Joystick(index)
    joysticks[js.get_instance_id()] = js
    print(f"OPENED {js.get_name()!r} axes={js.get_numaxes()} "
          f"buttons={js.get_numbuttons()} guid={js.get_guid()}")

for i in range(pygame.joystick.get_count()):
    open_js(i)

clock = pygame.time.Clock()
last_poll = 0.0
while True:
    for e in pygame.event.get():
        if e.type == pygame.JOYDEVICEADDED:
            open_js(e.device_index)
        elif e.type == pygame.JOYDEVICEREMOVED:
            joysticks.pop(e.instance_id, None)
            print("REMOVED", e.instance_id)
        elif e.type in (pygame.JOYAXISMOTION, pygame.JOYBUTTONDOWN,
                        pygame.JOYBUTTONUP, pygame.JOYHATMOTION):
            print(e)
        elif e.type == pygame.QUIT:
            sys.exit()

    # Also poll directly once a second, independent of the event queue.
    if time.time() - last_poll > 1.0 and joysticks:
        last_poll = time.time()
        for js in joysticks.values():
            print("poll:", [round(js.get_axis(i), 2) for i in range(js.get_numaxes())])
    clock.tick(60)