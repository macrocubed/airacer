import copy
import csv
import json
import math
import os
import pickle
import random
import sys
import time

import numpy as np
import pygame
import neat
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "neat_config.txt")
TRACK_FILE = os.path.join(HERE, "assets", "tracks", "track.json")
MODEL_DIR = os.path.join(HERE, "saved_models")
MODEL_FILE = os.path.join(MODEL_DIR, "best_genome_8input.pkl")
GENS_DIR = os.path.join(MODEL_DIR, "gens_8input") 
LOG_DIR = os.path.join(HERE, "experiments", "training_logs")

WIDE_BOI, TALL_BOI = 1200, 720
FPS_LIMIT = 240

# track pls dont touch
ROAD_CHONK = 70                       
NOODLE_SPACING = 15                    
SNACK_EVERY = 4                      
SNACK_RADIUS = ROAD_CHONK * 0.75    
MIN_TRACK_LENGTH = 800           
MAX_CLOSE_GAP = ROAD_CHONK * 3    

CAR_LONG, CAR_SKINNY = 22, 12
ZOOM_PUSH = 0.34                 
STOMP_PUSH = 0.36                   
SLIPPERY = 0.008                      
TOP_ZOOM = 10.0                         
WIGGLE_RATE = 0.08                   

# sensors (works somehow)
LASER_ANGLES = (-60, -30, 0, 30, 60)
LASER_RANGE = 260
LASER_STEPS = np.arange(2.0, LASER_RANGE + 1.0, 2.0)
LASER_NAMES = ("Left 60", "Left 30", "Ahead", "Right 30", "Right 60")
OBSTACLE_SENSOR_NAMES = ("Spikes", "Oil", "Boost")
OBSTACLE_SENSOR_RANGE = 190.0
OBSTACLE_RADIUS = 18
OUTPUT_NAMES = ("Gas", "Brake", "Steer")

# evolution of the doods
MAX_GENS = 40
MAX_FRAMES = 3600                  
SEED = 42                           

# fitness (progress + repeatable + fast lap rewards)
CHECKPOINT_LAP_BUDGET = 1200.0         
SPEEDY_LAP_BUDGET = 600.0              
NEARNESS_PRIZE = 20.0                   
SPEEDY_WINDOW = 100                   
LAP_PRIZE = 1200.0                     
FAST_LAP_BONUS = 600.0                
FAST_LAP_TARGET_SPEED = 4.0          
OUCH_PENALTY = 30.0                   
STUCK_PENALTY = 10.0                  
STUCK_LIMIT = 150                    
SLEEPY_SPEED = 0.4                    
SLEEPY_LIMIT = 45                      
OIL_DURATION = 90                  
BOOST_DURATION = 55                
BOOST_TOP_SPEED = 13.0

#colors
GRASS = (34, 90, 48)
ROAD_COLOR = (70, 70, 78)
EDGE_COLOR = (215, 215, 215)
GOLD = (255, 205, 40)
BLUEISH = (90, 160, 255)
PALETTE = [(230, 70, 70), (70, 140, 240), (240, 140, 50), (170, 90, 220),
           (60, 200, 200), (240, 100, 180), (150, 220, 80), (250, 250, 120)]
RACE_COLORS = [(235, 70, 70), (245, 165, 50), (90, 200, 255), (120, 255, 120)]

PANEL_W = 380                          


class StopTraining(Exception):
    """User pressed ESC"""


class AppQuit(Exception):
    """User closed window"""


def paint_disks(noodle, radius, width, height):
    """Boolean grid [x, y]: True within `radius` of any noodle point."""
    grid = np.zeros((width, height), dtype=bool)
    r = int(radius)
    gy, gx = np.ogrid[-r:r + 1, -r:r + 1]
    disk = (gx * gx + gy * gy) <= r * r
    for px, py in noodle.astype(int):
        x0, y0 = px - r, py - r
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(px + r + 1, width), min(py + r + 1, height)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        piece = disk[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        grid[cx0:cx1, cy0:cy1] |= piece
    return grid


class Track:
    def __init__(self, width=WIDE_BOI, height=TALL_BOI):
        self.width, self.height = width, height
        self.clear()

    def clear(self):
        self.pencil_dots = []
        self.is_ready = False
        self.complaint = ""
        self.noodle = None
        self.tarmac = None
        self.picture_pixels = None
        self.snack_spots = []
        self.snack_gaps = []
        self.obstacles = []            
        self.total_length = 0.0
        self.start_spot = (0.0, 0.0)
        self.start_wobble = 0.0

    # drawing (NONE OF US CAN DRAW!!!)
    def add_dot(self, pos):
        if not self.pencil_dots:
            self.pencil_dots.append((float(pos[0]), float(pos[1])))
            return
        lx, ly = self.pencil_dots[-1]
        if math.hypot(pos[0] - lx, pos[1] - ly) >= 6:
            self.pencil_dots.append((float(pos[0]), float(pos[1])))

    def looks_closed(self):
        if len(self.pencil_dots) < 20:
            return False
        (fx, fy), (lx, ly) = self.pencil_dots[0], self.pencil_dots[-1]
        return math.hypot(fx - lx, fy - ly) < 40

    # building + checking if it works or not
    def build(self):
        """Turn pencil_dots into a validated closed circuit. Returns True/False.
        On failure, self.complaint says why."""
        self.is_ready = False
        self.complaint = ""
        if len(self.pencil_dots) < 20:
            self.complaint = "Track too short - draw a bigger loop."
            return False
        dots = np.array(self.pencil_dots, dtype=float)
        gap = math.hypot(*(dots[-1] - dots[0]))
        if gap > MAX_CLOSE_GAP:
            self.complaint = "Loop is not closed - finish drawing near where you started."
            return False

        loop = np.vstack([dots, dots[:1]])
        seg = np.hypot(np.diff(loop[:, 0]), np.diff(loop[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        self.total_length = float(total)
        if total < MIN_TRACK_LENGTH:
            self.complaint = "Track too short (needs ~%d px of road)." % MIN_TRACK_LENGTH
            return False

        n = int(round(total / NOODLE_SPACING))
        targets = np.linspace(0.0, total, n, endpoint=False)
        noodle = np.stack([np.interp(targets, cum, loop[:, 0]),
                           np.interp(targets, cum, loop[:, 1])], axis=1)
        for _ in range(3): 
            noodle = (np.roll(noodle, 2, 0) + np.roll(noodle, 1, 0) + noodle
                      + np.roll(noodle, -1, 0) + np.roll(noodle, -2, 0)) / 5.0

        margin = ROAD_CHONK / 2 + 8
        if (noodle[:, 0].min() < margin or noodle[:, 1].min() < margin
                or noodle[:, 0].max() > self.width - margin
                or noodle[:, 1].max() > self.height - margin):
            self.complaint = "Track touches the window edge - keep it away from the border."
            return False
        dx = noodle[:, None, 0] - noodle[None, :, 0]
        dy = noodle[:, None, 1] - noodle[None, :, 1]
        dist = np.hypot(dx, dy)
        idx = np.arange(n)
        sep = np.abs(idx[:, None] - idx[None, :])
        sep = np.minimum(sep, n - sep)
        overlap = (sep * NOODLE_SPACING > 3 * ROAD_CHONK) & (dist < ROAD_CHONK * 1.15)
        if overlap.any():
            self.complaint = "Track crosses or touches itself - redraw it (press C)."
            return False

        self.noodle = noodle
        self.tarmac = paint_disks(noodle, ROAD_CHONK // 2, self.width, self.height)
        edge = paint_disks(noodle, ROAD_CHONK // 2 + 4, self.width, self.height)
        pic = np.empty((self.width, self.height, 3), dtype=np.uint8)
        pic[:, :] = GRASS
        pic[edge] = EDGE_COLOR
        pic[self.tarmac] = ROAD_COLOR
        self.picture_pixels = pic

        self.start_spot = (float(noodle[0, 0]), float(noodle[0, 1]))
        ahead = noodle[3] - noodle[0]
        self.start_wobble = math.atan2(ahead[1], ahead[0])

        ids = list(range(SNACK_EVERY, n, SNACK_EVERY))
        if ids and n - ids[-1] < SNACK_EVERY // 2 + 1:
            ids.pop()
        self.snack_spots = [(float(noodle[i, 0]), float(noodle[i, 1])) for i in ids]
        self.snack_spots.append(self.start_spot)
        gaps, prev = [], self.start_spot
        for spot in self.snack_spots:
            gaps.append(max(1.0, math.hypot(spot[0] - prev[0], spot[1] - prev[1])))
            prev = spot
        self.snack_gaps = gaps

        self.is_ready = True
        return True

    def is_road(self, px, py):
        ix, iy = int(px), int(py)
        if ix < 0 or iy < 0 or ix >= self.width or iy >= self.height:
            return False
        return bool(self.tarmac[ix, iy])

    def save(self, path=TRACK_FILE):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"pencil_dots": self.pencil_dots, "obstacles": self.obstacles}, f)

    def load(self, path=TRACK_FILE):
        with open(path) as f:
            data = json.load(f)
        self.clear()
        self.pencil_dots = [tuple(p) for p in data["pencil_dots"]]
        self.obstacles = data.get("obstacles", [])
        return self.build()


class Car:
    def __init__(self, track, net=None, tint=(255, 255, 255)):
        self.sideways, self.updown = track.start_spot
        self.wobble = track.start_wobble
        self.zoomies = 0.0
        self.net = net
        self.genome = None            
        self.tint = tint

        self.still_kicking = True
        self.went_boom = False
        self.got_stuck = False
        self.crossed_the_line = False

        self.snack_count = 0
        self.laps = 0
        self.next_snack = 0
        self.hunger_timer = 0
        self.sleepy_ticks = 0
        self.age = 0
        self.lap_start_age = 0
        self.lap_times = []
        self.fast_lap_bank = 0.0
        self.checkpoint_bank = 0.0
        self.speedy_bank = 0.0
        self.nearness_best = 0.0

        self.laser_readings = [1.0] * len(LASER_ANGLES)
        self.laser_tips = []
        self.trail = []          
        self.oil_ticks = 0
        self.boost_ticks = 0
        self.obstacle_cooldowns = {}

    # geometry, not dash.
    def corners(self):
        c, s = math.cos(self.wobble), math.sin(self.wobble)
        hl, hw = CAR_LONG / 2, CAR_SKINNY / 2
        pts = []
        for fx, fy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
            pts.append((self.sideways + fx * c - fy * s,
                        self.updown + fx * s + fy * c))
        return pts

    # sensurz
    def sense(self, track):
        readings, tips = [], []
        for deg in LASER_ANGLES:
            a = self.wobble + math.radians(deg)
            ca, sa = math.cos(a), math.sin(a)
            px = (self.sideways + ca * LASER_STEPS).astype(int)
            py = (self.updown + sa * LASER_STEPS).astype(int)
            inside = (px >= 0) & (px < track.width) & (py >= 0) & (py < track.height)
            blocked = np.ones(len(px), dtype=bool)
            blocked[inside] = ~track.tarmac[px[inside], py[inside]]
            if blocked.any():
                hit = float(LASER_STEPS[int(np.argmax(blocked))])
            else:
                hit = float(LASER_RANGE)
            readings.append(hit / LASER_RANGE)         
            tips.append((self.sideways + ca * hit, self.updown + sa * hit))
        self.laser_readings, self.laser_tips = readings, tips
        hazard_readings = []
        for obstacle_type in ("spikes", "oil", "boost"):
            nearest = OBSTACLE_SENSOR_RANGE
            for obstacle in track.obstacles:
                if obstacle["type"] == obstacle_type:
                    d = math.hypot(self.sideways - obstacle["x"], self.updown - obstacle["y"])
                    nearest = min(nearest, d)
            hazard_readings.append(max(0.0, 1.0 - nearest / OBSTACLE_SENSOR_RANGE))
        return readings + hazard_readings

    # physics (didn't make this part, i'll be honest)
    def drive(self, throttle, brake, steer):
        push = ZOOM_PUSH * (1.65 if self.boost_ticks > 0 else 1.0)
        self.zoomies += push * throttle - STOMP_PUSH * brake
        self.zoomies *= (1.0 - SLIPPERY)
        speed_limit = BOOST_TOP_SPEED if self.boost_ticks > 0 else TOP_ZOOM
        self.zoomies = max(0.0, min(speed_limit, self.zoomies))
        grip = min(1.0, self.zoomies / 1.5)            
        if self.oil_ticks > 0:
            grip *= 0.28
        self.wobble += steer * WIGGLE_RATE * grip
        self.sideways += math.cos(self.wobble) * self.zoomies
        self.updown += math.sin(self.wobble) * self.zoomies

    # 1 sim frame
    def step(self, track):
        if not self.still_kicking:
            return
        self.oil_ticks = max(0, self.oil_ticks - 1)
        self.boost_ticks = max(0, self.boost_ticks - 1)
        self.obstacle_cooldowns = {k: v - 1 for k, v in self.obstacle_cooldowns.items() if v > 1}
        readings = self.sense(track)
        outs = self.net.activate(readings)
        throttle = (max(-1.0, min(1.0, outs[0])) + 1.0) / 2.0
        brake = max(0.0, (outs[1] - 0.25) / 0.75)    
        brake = min(1.0, brake)
        steer = max(-1.0, min(1.0, outs[2]))
        self.drive(throttle, brake, steer)

        self.age += 1
        self.hunger_timer += 1
        if self.age % 2 == 0:
            self.trail.append((self.sideways, self.updown))
            if len(self.trail) > 60:
                self.trail.pop(0)

        self.check_obstacles(track)
        if not self.still_kicking:
            return

        car_corners = self.corners()
        corners_on_road = sum(1 for cx, cy in car_corners if track.is_road(cx, cy))

        if not track.is_road(self.sideways, self.updown) or corners_on_road < 3:
            self.went_boom = True
            self.still_kicking = False
            return

        self.check_snacks(track)
        if not self.still_kicking:
            return

        self.sleepy_ticks = self.sleepy_ticks + 1 if self.zoomies < SLEEPY_SPEED else 0
        if self.hunger_timer > STUCK_LIMIT or self.sleepy_ticks > SLEEPY_LIMIT:
            self.got_stuck = True
            self.still_kicking = False

    def check_obstacles(self, track):
        for i, obstacle in enumerate(track.obstacles):
            if self.obstacle_cooldowns.get(i, 0) > 0:
                continue
            d = math.hypot(self.sideways - obstacle["x"], self.updown - obstacle["y"])
            if d <= OBSTACLE_RADIUS + 8:
                kind = obstacle["type"]
                self.obstacle_cooldowns[i] = 35
                if kind == "spikes":
                    self.went_boom = True
                    self.still_kicking = False
                    return
                elif kind == "oil":
                    self.oil_ticks = OIL_DURATION
                elif kind == "boost":
                    self.boost_ticks = BOOST_DURATION

    def check_snacks(self, track):
        gx, gy = track.snack_spots[self.next_snack]
        d = math.hypot(self.sideways - gx, self.updown - gy)
        if d < SNACK_RADIUS:
            self.snack_count += 1
            checkpoint_count = max(1, len(track.snack_spots))
            self.checkpoint_bank += CHECKPOINT_LAP_BUDGET / checkpoint_count
            self.speedy_bank += (SPEEDY_LAP_BUDGET / checkpoint_count) * max(
                0.0, 1.0 - self.hunger_timer / SPEEDY_WINDOW)
            self.hunger_timer = 0
            self.nearness_best = 0.0
            self.next_snack += 1
            if self.next_snack >= len(track.snack_spots):  
                self.next_snack = 0
                self.laps += 1
                lap_frames = self.age - self.lap_start_age
                self.lap_times.append(lap_frames)
                self.lap_start_age = self.age
           
                target_frames = max(1.0, track.total_length / FAST_LAP_TARGET_SPEED)
                speed_fraction = max(0.0, 1.0 - lap_frames / target_frames)
                self.fast_lap_bank += FAST_LAP_BONUS * speed_fraction
                self.crossed_the_line = True
          
        else:
            gap = track.snack_gaps[self.next_snack]
            near = NEARNESS_PRIZE * max(0.0, 1.0 - d / gap)
            self.nearness_best = max(self.nearness_best, near)

    # fitness
    def fitness(self):
        score = (self.checkpoint_bank
                 + self.speedy_bank
                 + self.nearness_best
                 + self.laps * LAP_PRIZE
                 + self.fast_lap_bank)
        if self.went_boom:
            score -= OUCH_PENALTY
        if self.got_stuck:
            score -= STUCK_PENALTY
        return score

    def status_text(self):
        if self.crossed_the_line and self.still_kicking:
            return "driving (%d laps, %d checkpoints)" % (self.laps, self.snack_count)
        if self.crossed_the_line:
            return "finished (%d laps)" % self.laps
        if self.went_boom:
            return "crashed (%d checkpoints)" % self.snack_count
        if self.got_stuck:
            return "stalled (%d checkpoints)" % self.snack_count
        return "driving (%d checkpoints)" % self.snack_count



def load_config():
    return neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                       neat.DefaultSpeciesSet, neat.DefaultStagnation, CONFIG_PATH)


def evaluate_population(genomes, config, track, on_frame=None):
    """Run every genome on the track simultaneously, assign genome.fitness.
    `on_frame(cars, frame, living)` is optional (used for rendering/events)."""
    cars = []
    for i, (_, genome) in enumerate(genomes):
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        car = Car(track, net, PALETTE[i % len(PALETTE)])
        car.genome = genome
        cars.append(car)
    for frame in range(MAX_FRAMES):
        for car in cars:
            car.step(track)
        living = sum(1 for c in cars if c.still_kicking)
        if on_frame is not None:
            on_frame(cars, frame, living)
        if living == 0:
            break
    for (_, genome), car in zip(genomes, cars):
        genome.fitness = car.fitness()
    return cars


def save_best(genome, fitness, generation):
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"genome": genome, "fitness": fitness, "generation": generation}, f)


def load_best():
    if not os.path.exists(MODEL_FILE):
        return None
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


def save_gen_best(genome, fitness, generation):
    os.makedirs(GENS_DIR, exist_ok=True)
    path = os.path.join(GENS_DIR, "gen_%03d.pkl" % generation)
    with open(path, "wb") as f:
        pickle.dump({"genome": genome, "fitness": fitness, "generation": generation}, f)


def clear_gen_snapshots():
    os.makedirs(GENS_DIR, exist_ok=True)
    for name in os.listdir(GENS_DIR):
        if name.endswith(".pkl"):
            os.remove(os.path.join(GENS_DIR, name))


def load_gen_snapshots():
    snaps = []
    if os.path.isdir(GENS_DIR):
        for name in sorted(os.listdir(GENS_DIR)):
            if name.endswith(".pkl"):
                with open(os.path.join(GENS_DIR, name), "rb") as f:
                    snaps.append(pickle.load(f))
    return snaps


def pick_snapshots(snaps, k=4):
    """Evenly spaced picks including the first and last generation."""
    if len(snaps) <= k:
        return list(snaps)
    ids = sorted({int(round(i * (len(snaps) - 1) / (k - 1))) for i in range(k)})
    return [snaps[i] for i in ids]


class SpeciesWatcher(neat.reporting.BaseReporter):
    """Remembers how many species existed each generation."""

    def __init__(self):
        self.counts = []

    def end_generation(self, config, population, species_set):
        self.counts.append(len(species_set.species))


class Display:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("AI Racer")
        self.potato = pygame.display.set_mode((WIDE_BOI, TALL_BOI))
        self.clock = pygame.time.Clock()
        self.fonty = pygame.font.SysFont("consolas", 16)
        self.tiny_fonty = pygame.font.SysFont("consolas", 12)
        self.road_surface = None

    def set_track(self, track):
        self.road_surface = (pygame.surfarray.make_surface(track.picture_pixels)
                             if track.is_ready else None)

    def draw_track(self, track, show_snacks=False):
        self.potato.fill(GRASS)
        if track.is_ready and self.road_surface is not None:
            self.potato.blit(self.road_surface, (0, 0))
            sx, sy = track.start_spot
            nx, ny = -math.sin(track.start_wobble), math.cos(track.start_wobble)
            half = ROAD_CHONK / 2
            pygame.draw.line(self.potato, (255, 255, 255),
                             (sx - nx * half, sy - ny * half), (sx + nx * half, sy + ny * half), 4)
            for obstacle in track.obstacles:
                ox, oy = int(obstacle["x"]), int(obstacle["y"])
                if obstacle["type"] == "spikes":
                    pygame.draw.circle(self.potato, (115, 25, 25), (ox, oy), OBSTACLE_RADIUS + 3)
                    for angle in range(0, 360, 60):
                        a = math.radians(angle)
                        tip = (ox + math.cos(a) * 17, oy + math.sin(a) * 17)
                        left = (ox + math.cos(a + 0.45) * 7, oy + math.sin(a + 0.45) * 7)
                        right = (ox + math.cos(a - 0.45) * 7, oy + math.sin(a - 0.45) * 7)
                        pygame.draw.polygon(self.potato, (245, 65, 65), [tip, left, right])
                elif obstacle["type"] == "oil":
                    pygame.draw.ellipse(self.potato, (20, 25, 45), (ox - 20, oy - 12, 40, 24))
                    pygame.draw.ellipse(self.potato, (70, 85, 125), (ox - 11, oy - 7, 17, 5))
                elif obstacle["type"] == "boost":
                    pygame.draw.rect(self.potato, (20, 150, 175), (ox - 20, oy - 13, 40, 26), border_radius=4)
                    for shift in (-9, 3):
                        pygame.draw.polygon(self.potato, (210, 255, 255),
                                            [(ox + shift - 4, oy - 8), (ox + shift + 5, oy),
                                             (ox + shift - 4, oy + 8)])
            if show_snacks:
                for gx, gy in track.snack_spots:
                    pygame.draw.circle(self.potato, (255, 230, 90), (int(gx), int(gy)), 3)
        elif len(track.pencil_dots) > 1:
            pygame.draw.lines(self.potato, (240, 240, 240), False, track.pencil_dots, 3)

    def draw_cars(self, cars, leader=None, show_lasers=True, keep_colors=False):
        for car in cars:
            if car is leader:
                continue
            if keep_colors:
                if car.still_kicking or car.crossed_the_line:
                    color = car.tint
                else:
                    color = tuple(int(v * 0.4) for v in car.tint)
            elif car.crossed_the_line:
                color = (90, 230, 110)
            elif car.still_kicking:
                color = car.tint
            else:
                color = (95, 95, 95)
            pygame.draw.polygon(self.potato, color, car.corners())
            if car.boost_ticks > 0:
                pygame.draw.circle(self.potato, (70, 235, 255),
                                   (int(car.sideways), int(car.updown)), 17, 2)
            elif car.oil_ticks > 0:
                pygame.draw.circle(self.potato, (255, 175, 65),
                                   (int(car.sideways), int(car.updown)), 17, 2)
            if keep_colors:
                pygame.draw.polygon(self.potato, (255, 255, 255) if car.crossed_the_line else (0, 0, 0),
                                    car.corners(), 2)
        if leader is not None:
            trail = leader.trail
            for i in range(1, len(trail)):
                fade = i / len(trail)
                color = (int(255 * fade), int(205 * fade), int(40 * fade))
                pygame.draw.line(self.potato, color, trail[i - 1], trail[i], 3)
            if show_lasers and leader.still_kicking:
                for tip in leader.laser_tips:
                    pygame.draw.line(self.potato, (255, 255, 255),
                                     (leader.sideways, leader.updown), tip, 1)
                    pygame.draw.circle(self.potato, (255, 80, 80), (int(tip[0]), int(tip[1])), 3)
            pygame.draw.polygon(self.potato, GOLD, leader.corners())
            pygame.draw.polygon(self.potato, (0, 0, 0), leader.corners(), 2)
            if leader.boost_ticks > 0:
                pygame.draw.circle(self.potato, (70, 235, 255),
                                   (int(leader.sideways), int(leader.updown)), 19, 3)
            elif leader.oil_ticks > 0:
                pygame.draw.circle(self.potato, (255, 175, 65),
                                   (int(leader.sideways), int(leader.updown)), 19, 3)

    def draw_hud(self, lines):
        """Draw readable HUD text without letting long lines escape the panel."""
        panel_width = 770
        text_x = 16
        max_text_width = panel_width - 20
        line_height = 20
        wrapped = []

        for line in lines:
            words = str(line).split()
            current = ""
            for word in words:
                candidate = word if not current else current + " " + word
                if self.fonty.size(candidate)[0] <= max_text_width:
                    current = candidate
                else:
                    if current:
                        wrapped.append(current)
                    current = word
            if current:
                wrapped.append(current)

        height = 12 + line_height * len(wrapped)
        panel = pygame.Surface((panel_width, height), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 165))
        self.potato.blit(panel, (8, 8))

        for i, line in enumerate(wrapped):
            img = self.fonty.render(line, True, (255, 255, 255))
            self.potato.blit(img, (text_x, 13 + line_height * i))
        return 8 + height

    def draw_legend(self, entries, x, y):
        """entries: list of (color, text). Panel width follows the longest label."""
        label_width = max((self.fonty.size(str(text))[0] for _, text in entries), default=0)
        panel_width = max(180, label_width + 56)
        panel = pygame.Surface((panel_width, 8 + 26 * len(entries)), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 150))
        self.potato.blit(panel, (x, y))
        for i, (color, text) in enumerate(entries):
            pygame.draw.rect(self.potato, color, (x + 10, y + 10 + 26 * i, 16, 16))
            img = self.fonty.render(str(text), True, (255, 255, 255))
            self.potato.blit(img, (x + 36, y + 8 + 26 * i))

    # the brain itself
    def draw_network(self, genome, net, x, y, w, h, title):
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 175))
        self.potato.blit(panel, (x, y))

        brain_in = [-(i + 1) for i in range(len(LASER_ANGLES) + len(OBSTACLE_SENSOR_NAMES))]
        brain_out = [0, 1, 2]
        conns = [(a, b, c.weight) for (a, b), c in genome.connections.items() if c.enabled]
        hidden = sorted(k for k in genome.nodes if k not in brain_out)

        depth = {k: 1 for k in hidden}
        for _ in range(len(hidden) + 1):
            for a, b, _w in conns:
                if b in depth:
                    da = 0 if a in brain_in else depth.get(a, 1)
                    if da + 1 > depth[b]:
                        depth[b] = da + 1
        columns = [brain_in]
        for d in sorted(set(depth.values())):
            columns.append([k for k in hidden if depth[k] == d])
        columns.append(brain_out)

        title_text = "%s  (%d hidden, %d links)" % (title, len(hidden), len(conns))
        while title_text and self.fonty.size(title_text)[0] > w - 20:
            title_text = title_text[:-2] + "…"
        title_img = self.fonty.render(title_text, True, (255, 255, 255))
        self.potato.blit(title_img, (x + 10, y + 6))

        left, right = x + 95, x + w - 80
        top, bottom = y + 40, y + h - 14
        pos = {}
        for ci, col in enumerate(columns):
            cx = left + (right - left) * ci / max(1, len(columns) - 1)
            for ri, k in enumerate(col):
                cy = top + (bottom - top) * (ri + 0.5) / len(col)
                pos[k] = (cx, cy)

        for a, b, wgt in conns:                         
            if a in pos and b in pos:
                s = min(1.0, abs(wgt) / 2.5)
                base = (90, 190, 255) if wgt > 0 else (255, 120, 90)
                color = tuple(int(25 + (c - 25) * s) for c in base)
                width = 1 if s < 0.4 else (2 if s < 0.75 else 3)
                pygame.draw.line(self.potato, color, pos[a], pos[b], width)

        values = getattr(net, "values", {})
        for k, (px, py) in pos.items():               
            v = float(values.get(k, 0.0))
            level = v if k in brain_in else (v + 1.0) / 2.0
            level = max(0.0, min(1.0, level))
            fill = (int(50 + 205 * level), int(50 + 180 * level), int(70 * (1 - level) + 30))
            pygame.draw.circle(self.potato, fill, (int(px), int(py)), 10)
            pygame.draw.circle(self.potato, (255, 255, 255), (int(px), int(py)), 10, 1)
            if k in brain_in:
                input_index = -k - 1
                input_names = LASER_NAMES + OBSTACLE_SENSOR_NAMES
                label = self.tiny_fonty.render(input_names[input_index], True, (220, 220, 220))
                self.potato.blit(label, (px - 15 - label.get_width(), py - 7))
            elif k in brain_out:
                label = self.tiny_fonty.render(OUTPUT_NAMES[k], True, (220, 220, 220))
                self.potato.blit(label, (px + 16, py - 7))

    
    def draw_graph(self, history, species_counts, x, y, w, h):
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 175))
        self.potato.blit(panel, (x, y))
        self.potato.blit(self.tiny_fonty.render("Fitness per generation", True, (255, 255, 255)),
                         (x + 10, y + 6))
        pygame.draw.rect(self.potato, GOLD, (x + w - 190, y + 10, 10, 10))
        self.potato.blit(self.tiny_fonty.render("best", True, (230, 230, 230)), (x + w - 175, y + 8))
        pygame.draw.rect(self.potato, BLUEISH, (x + w - 120, y + 10, 10, 10))
        self.potato.blit(self.tiny_fonty.render("average", True, (230, 230, 230)), (x + w - 105, y + 8))
        if not history:
            return
        gx0, gy0, gx1, gy1 = x + 55, y + 38, x + w - 15, y + h - 28
        bests = [row[1] for row in history]
        means = [row[2] for row in history]
        lo = min(min(bests), min(means), 0.0)
        hi = max(max(bests), 1.0)
        if hi - lo < 1.0:
            hi = lo + 1.0

        def px(g):
            return gx0 + (gx1 - gx0) * (g - 1) / max(1, MAX_GENS - 1)

        def py(v):
            return gy1 - (gy1 - gy0) * (v - lo) / (hi - lo)

        pygame.draw.line(self.potato, (150, 150, 150), (gx0, gy0), (gx0, gy1), 1)
        pygame.draw.line(self.potato, (150, 150, 150), (gx0, gy1), (gx1, gy1), 1)
        self.potato.blit(self.tiny_fonty.render("%d" % hi, True, (200, 200, 200)), (x + 6, gy0 - 6))
        self.potato.blit(self.tiny_fonty.render("%d" % lo, True, (200, 200, 200)), (x + 6, gy1 - 8))
        self.potato.blit(self.tiny_fonty.render("gen 1", True, (200, 200, 200)), (gx0 - 10, gy1 + 6))
        self.potato.blit(self.tiny_fonty.render("gen %d" % MAX_GENS, True, (200, 200, 200)),
                         (gx1 - 40, gy1 + 6))
        for series, color in ((means, BLUEISH), (bests, GOLD)):
            pts = [(px(row[0]), py(v)) for row, v in zip(history, series)]
            if len(pts) > 1:
                pygame.draw.lines(self.potato, color, False, pts, 3)
            for p in pts:
                pygame.draw.circle(self.potato, color, (int(p[0]), int(p[1])), 4)
        for row in history:                             
            if row[3] > 0:
                pygame.draw.circle(self.potato, (110, 255, 120), (int(px(row[0])), int(gy0 - 8)), 5)

    def flip(self):
        pygame.display.flip()


class TrainingSession:
    def __init__(self, display, track):
        self.display, self.track = display, track
        self.config = load_config()
        self.pop_size = self.config.pop_size
        self.num_hidden = self.config.genome_config.num_hidden
        self.generation = 0
        self.best_fit = -float("inf")
        self.best_gen = 0
        self.best_genome = None
        self.history = []               
        self.species_watcher = SpeciesWatcher()
        self.skip = 1                
        self.show_lasers = True
        self.show_snacks = False
        self.show_net = True
        self.show_graph = True
        self.status = "Starting..."
        self.ever_finished = False

        clear_gen_snapshots()
        os.makedirs(LOG_DIR, exist_ok=True)
        self.log_path = os.path.join(LOG_DIR, "run_%s.csv" % time.strftime("%Y%m%d_%H%M%S"))
        with open(self.log_path, "w", newline="") as f:
            csv.writer(f).writerow(["generation", "best_fitness", "mean_fitness",
                                    "best_checkpoints", "finishers"])

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise AppQuit
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    raise StopTraining
                elif event.key == pygame.K_v:
                    self.show_lasers = not self.show_lasers
                elif event.key == pygame.K_g:
                    self.show_snacks = not self.show_snacks
                elif event.key == pygame.K_n:
                    self.show_net = not self.show_net
                elif event.key == pygame.K_f:
                    self.show_graph = not self.show_graph
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    self.skip = (1, 4, 16, 64)[event.key - pygame.K_1]

    def on_frame(self, cars, frame, living):
        self.handle_events()
        if frame % self.skip != 0 and living > 0:
            return
        pool = [c for c in cars if c.still_kicking] or cars
        leader = max(pool, key=lambda c: c.fitness())
        self.display.draw_track(self.track, self.show_snacks)
        self.display.draw_cars(cars, leader, self.show_lasers)
        total = len(self.track.snack_spots)
        species = self.species_watcher.counts[-1] if self.species_watcher.counts else "-"
        best_lap = min(leader.lap_times) if leader.lap_times else None
        best_lap_text = "%.1fs" % (best_lap / FPS_LIMIT) if best_lap else "--"
        obstacle_counts = {kind: sum(1 for o in self.track.obstacles if o["type"] == kind)
                           for kind in ("spikes", "oil", "boost")}
        lines = [
            "Generation %d / %d      Frame %d / %d" % (self.generation, MAX_GENS, frame, MAX_FRAMES),
            "Alive: %d / %d      Species: %s" % (living, len(cars), species),
            "Network: %d inputs -> %d hidden -> 3 outputs" % (len(LASER_ANGLES) + len(OBSTACLE_SENSOR_NAMES), self.num_hidden),
            "Best fitness now: %.1f   all-time: %.1f" % (leader.fitness(), max(self.best_fit, -9999.0)),
            "Leader checkpoints: %d  (%d per lap)  laps: %d" % (leader.snack_count, total, leader.laps),
            "Obstacles: spikes %d | oil %d | boost %d" % (obstacle_counts["spikes"], obstacle_counts["oil"], obstacle_counts["boost"]),
            "Best lap: %s   Lap reward: %d (+ up to %d pace bonus)" % (best_lap_text, LAP_PRIZE, FAST_LAP_BONUS),
            "Speed x%d  [1-4] speed [V] sensors [G] checkpoints" % self.skip,
            "[N] network [F] graph [ESC] stop      Status: " + self.status,
        ]
        self.display.draw_hud(lines)
        px = WIDE_BOI - PANEL_W - 10
        if self.show_net and leader.genome is not None:
            self.display.draw_network(leader.genome, leader.net, px, 8, PANEL_W, 285,
                                      "Leader's brain")
        if self.show_graph:
            self.display.draw_graph(self.history, self.species_watcher.counts,
                                    px, 302, PANEL_W, 185)
        self.display.flip()
        self.display.clock.tick(FPS_LIMIT)

    def eval_genomes(self, genomes, config):
        self.generation += 1
        self.status = "Training"
        cars = evaluate_population(genomes, config, self.track, self.on_frame)

        fits = [g.fitness for _, g in genomes]
        best_i = int(np.argmax(fits))
        finishers = sum(1 for c in cars if c.crossed_the_line)
        mean = float(np.mean(fits))
        save_gen_best(genomes[best_i][1], fits[best_i], self.generation)
        if fits[best_i] > self.best_fit:
            self.best_fit = fits[best_i]
            self.best_gen = self.generation
            self.best_genome = copy.deepcopy(genomes[best_i][1])
            save_best(self.best_genome, self.best_fit, self.generation)
        if finishers:
            self.ever_finished = True
        self.history.append((self.generation, fits[best_i], mean, finishers))
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([self.generation, "%.2f" % fits[best_i], "%.2f" % mean,
                                    cars[best_i].snack_count, finishers])
        self.status = "Gen %d done: best %.1f, %d finished a lap" % (self.generation, fits[best_i], finishers)

    def summary(self):
        lap = "a lap WAS completed" if self.ever_finished else "no full lap yet"
        return ("Training over: best fitness %.1f (gen %d), %s. [D] watch it, [E] evolution race. Log: %s"
                % (self.best_fit, self.best_gen, lap, os.path.basename(self.log_path)))


def run_training(display, track):
    random.seed(SEED)                       
    session = TrainingSession(display, track)
    pop = neat.Population(session.config)
    pop.add_reporter(session.species_watcher)
    try:
        pop.run(session.eval_genomes, MAX_GENS)
    except StopTraining:
        pass
    return session


def run_demo(display, track, saved):
    config = load_config()
    net = neat.nn.FeedForwardNetwork.create(saved["genome"], config)
    show_lasers, show_snacks = True, False
    car = Car(track, net, GOLD)
    wait = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise AppQuit
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                elif event.key == pygame.K_r:
                    car, wait = Car(track, net, GOLD), 0
                elif event.key == pygame.K_v:
                    show_lasers = not show_lasers
                elif event.key == pygame.K_g:
                    show_snacks = not show_snacks
        if car.still_kicking:
            car.step(track)
        else:
            wait += 1
            if wait > 240:
                car, wait = Car(track, net, GOLD), 0
        if car.went_boom:
            result = "Crashed"
        elif car.got_stuck:
            result = "Got stuck"
        else:
            best_lap = min(car.lap_times) if car.lap_times else None
            result = "Driving | best lap: %s" % ("%.1fs" % (best_lap / FPS_LIMIT) if best_lap else "--")
        display.draw_track(track, show_snacks)
        display.draw_cars([car], car, show_lasers)
        display.draw_hud([
            "DEMO - best genome (gen %d, fitness %.1f)" % (saved["generation"], saved["fitness"]),
            "Checkpoints: %d / %d   Laps: %d" % (car.snack_count, len(track.snack_spots), car.laps),
            "Result: " + result,
            "[R] restart  [V] sensors  [G] checkpoints  [ESC] back",
        ])
        display.draw_network(saved["genome"], net, WIDE_BOI - PANEL_W - 10, 8, PANEL_W, 285,
                             "Best genome's brain")
        display.flip()
        display.clock.tick(FPS_LIMIT)


def run_race(display, track, snaps):
    config = load_config()

    def fresh():
        cars = []
        for i, snap in enumerate(snaps):
            net = neat.nn.FeedForwardNetwork.create(snap["genome"], config)
            car = Car(track, net, RACE_COLORS[i % len(RACE_COLORS)])
            car.genome = snap["genome"]
            cars.append(car)
        return cars

    cars, wait = fresh(), 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise AppQuit
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                elif event.key == pygame.K_r:
                    cars, wait = fresh(), 0
        for car in cars:
            car.step(track)
        if not any(c.still_kicking for c in cars):
            wait += 1
            if wait > 360:
                cars, wait = fresh(), 0
        display.draw_track(track, False)
        display.draw_cars(list(reversed(cars)), None, False, keep_colors=True)
        bottom = display.draw_hud(["EVOLUTION RACE - same track, same physics, same start",
                                   "[R] restart  [ESC] back"])
        entries = [(car.tint, "Gen %-3d %s" % (snap["generation"], car.status_text()))
                   for car, snap in zip(cars, snaps)]
        display.draw_legend(entries, 8, bottom + 8)
        display.flip()
        display.clock.tick(FPS_LIMIT)

def main():
    display = Display()
    track = Track()
    drawing = False
    selected_obstacle = "spikes"
    note = "Draw a loop with the mouse. Loop back to your start, or press ENTER."
    note_until = time.time() + 8

    def try_build():
        nonlocal note, note_until
        if track.build():
            display.set_track(track)
            note = "Track OK (%d checkpoints). Press T to train." % len(track.snack_spots)
        else:
            note = track.complaint
        note_until = time.time() + 8

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise AppQuit
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if track.is_ready:
                        if track.is_road(*event.pos):
                            track.obstacles.append({"x": float(event.pos[0]), "y": float(event.pos[1]),
                                                    "type": selected_obstacle})
                            note, note_until = "Placed %s. Right-click an obstacle to remove it." % selected_obstacle, time.time() + 3
                        else:
                            note, note_until = "Place obstacles on the road.", time.time() + 3
                    else:
                        drawing = True
                        track.add_dot(event.pos)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3 and track.is_ready:
                    if track.obstacles:
                        nearest_i = min(range(len(track.obstacles)), key=lambda i: math.hypot(
                            track.obstacles[i]["x"] - event.pos[0], track.obstacles[i]["y"] - event.pos[1]))
                        nearest = track.obstacles[nearest_i]
                        if math.hypot(nearest["x"] - event.pos[0], nearest["y"] - event.pos[1]) <= 45:
                            track.obstacles.pop(nearest_i)
                            note, note_until = "Obstacle removed.", time.time() + 3
                elif event.type == pygame.MOUSEMOTION and drawing:
                    track.add_dot(event.pos)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and drawing:
                    drawing = False
                    if track.looks_closed():
                        try_build()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        raise AppQuit
                    elif event.key == pygame.K_1:
                        selected_obstacle = "spikes"
                        note, note_until = "Selected spikes. Left-click the road to place.", time.time() + 3
                    elif event.key == pygame.K_2:
                        selected_obstacle = "oil"
                        note, note_until = "Selected oil spill. Left-click the road to place.", time.time() + 3
                    elif event.key == pygame.K_3:
                        selected_obstacle = "boost"
                        note, note_until = "Selected boost pad. Left-click the road to place.", time.time() + 3
                    elif event.key == pygame.K_c:
                        track.clear()
                        display.set_track(track)
                        note, note_until = "Track cleared.", time.time() + 3
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if not track.is_ready:
                            try_build()
                    elif event.key == pygame.K_s:
                        if track.pencil_dots:
                            track.save()
                            note, note_until = "Track saved to assets/tracks/track.json", time.time() + 4
                    elif event.key == pygame.K_l:
                        if os.path.exists(TRACK_FILE):
                            track.load()
                            display.set_track(track)
                            note = "Track loaded." if track.is_ready else track.complaint
                        else:
                            note = "No saved track found."
                        note_until = time.time() + 4
                    elif event.key == pygame.K_t:
                        if not track.is_ready:
                            note = track.complaint or "Draw and close a valid track first."
                            note_until = time.time() + 5
                        else:
                            session = run_training(display, track)
                            note, note_until = session.summary(), time.time() + 20
                    elif event.key == pygame.K_d:
                        saved = load_best()
                        if not track.is_ready:
                            note = "Draw and close a valid track first."
                        elif saved is None:
                            note = "No saved genome yet - train first (T)."
                        else:
                            run_demo(display, track, saved)
                            note = ""
                        note_until = time.time() + 5
                    elif event.key == pygame.K_e:
                        snaps = pick_snapshots(load_gen_snapshots())
                        if not track.is_ready:
                            note = "Draw and close a valid track first."
                        elif len(snaps) < 2:
                            note = "Need at least 2 trained generations - train first (T)."
                        else:
                            run_race(display, track, snaps)
                            note = ""
                        note_until = time.time() + 5

            display.draw_track(track, show_snacks=True)
            lines = ["AI RACER - track editor",
                     "[mouse] draw | after build: 1 spikes / 2 oil / 3 boost, left-click place, right-click remove",
                     "[ENTER] build  [C] clear  [S]/[L] save/load  [T] train  [D] demo  [E] evolution race"]
            if note and time.time() < note_until:
                lines.append(note)
            display.draw_hud(lines)
            display.flip()
            display.clock.tick(FPS_LIMIT)
    except AppQuit:
        pass
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    try:
        main()
    except AppQuit:
        pass
    finally:
        pygame.quit()
