import csv
import math
import os
import random
import sys
from collections import deque
import pygame
from pygame.math import Vector2

try:
    import joblib
except ImportError:
    joblib = None

# المسار الأساسي للمشروع لضمان تحميل الصور والصوت والخط والنموذج دون أخطاء
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def asset_path(rel_path):
    return os.path.join(BASE_DIR, rel_path)


# الاتجاهات بترتيب عقارب الساعة لحساب قرارات الذكاء الاصطناعي النسبية
DIR_UP = Vector2(0, -1)
DIR_RIGHT = Vector2(1, 0)
DIR_DOWN = Vector2(0, 1)
DIR_LEFT = Vector2(-1, 0)
DIRS = [DIR_UP, DIR_RIGHT, DIR_DOWN, DIR_LEFT]
MAX_RAY_DIST = 10


class DataLogger:
    """مسجّل بيانات اللعب البشري في ملف CSV."""
    def __init__(self, filename="snake_dataset.csv"):
        self.filepath = asset_path(filename)
        self.headers = [
            "game_id",
            "dist_front",
            "dist_right",
            "dist_left",
            "dist_front_right",
            "dist_front_left",
            "danger_front",
            "danger_right",
            "danger_left",
            "food_rel_front",
            "food_rel_right",
            "snake_len_norm",
            "action",
            "final_score",
        ]
        self.game_id = self._load_last_game_id() + 1
        self.total_saved = 0
        self.buffer = []
        self._ensure_header()

    def _ensure_header(self):
        if not os.path.isfile(self.filepath) or os.path.getsize(self.filepath) == 0:
            with open(self.filepath, mode="w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.headers)

    def _load_last_game_id(self):
        if not os.path.isfile(self.filepath) or os.path.getsize(self.filepath) == 0:
            return 0
        last_id = 0
        try:
            with open(self.filepath, mode="r", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if row:
                        last_id = int(row[0])
        except Exception:
            return 0
        return last_id

    def add_step(self, features, action):
        self.buffer.append((features, action))

    def flush_game(self, final_score, drop_last_fatal=True):
        if drop_last_fatal and self.buffer:
            self.buffer.pop()
        if not self.buffer:
            return
        with open(self.filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for features, action in self.buffer:
                row = [self.game_id] + [round(v, 4) for v in features] + [action, final_score]
                writer.writerow(row)
        self.total_saved += len(self.buffer)
        self.buffer.clear()
        self.game_id += 1


class Particle:
    def __init__(self, x, y, color):
        angle = random.uniform(0, math.pi * 2)
        speed = random.uniform(1.5, 5.0)
        self.x = float(x)
        self.y = float(y)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.life = random.randint(15, 30)
        self.max_life = self.life
        self.color = color
        self.size = random.randint(3, 6)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vx *= 0.93
        self.vy *= 0.93
        self.life -= 1

    def draw(self, surface):
        if self.life > 0:
            r = max(1, int(self.size * (self.life / self.max_life)))
            pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), r)


class SNAKE:
    def __init__(self):
        self.head_up = pygame.image.load(asset_path("Graphics/head_up.png")).convert_alpha()
        self.head_down = pygame.image.load(asset_path("Graphics/head_down.png")).convert_alpha()
        self.head_right = pygame.image.load(asset_path("Graphics/head_right.png")).convert_alpha()
        self.head_left = pygame.image.load(asset_path("Graphics/head_left.png")).convert_alpha()

        self.tail_up = pygame.image.load(asset_path("Graphics/tail_up.png")).convert_alpha()
        self.tail_down = pygame.image.load(asset_path("Graphics/tail_down.png")).convert_alpha()
        self.tail_right = pygame.image.load(asset_path("Graphics/tail_right.png")).convert_alpha()
        self.tail_left = pygame.image.load(asset_path("Graphics/tail_left.png")).convert_alpha()

        self.body_vertical = pygame.image.load(asset_path("Graphics/body_vertical.png")).convert_alpha()
        self.body_horizontal = pygame.image.load(asset_path("Graphics/body_horizontal.png")).convert_alpha()

        self.body_tr = pygame.image.load(asset_path("Graphics/body_tr.png")).convert_alpha()
        self.body_tl = pygame.image.load(asset_path("Graphics/body_tl.png")).convert_alpha()
        self.body_br = pygame.image.load(asset_path("Graphics/body_br.png")).convert_alpha()
        self.body_bl = pygame.image.load(asset_path("Graphics/body_bl.png")).convert_alpha()

        self.crunch_sound = pygame.mixer.Sound(asset_path("Sound/crunch.wav"))
        self.head = self.head_right
        self.tail = self.tail_left
        self.reset()

    def draw_snake(self):
        self.update_head_graphics()
        self.update_tail_graphics()

        for index, block in enumerate(self.body):
            x_pos = int(block.x * cell_size)
            y_pos = int(block.y * cell_size)
            block_rect = pygame.Rect(x_pos, y_pos, cell_size, cell_size)

            if index == 0:
                screen.blit(self.head, block_rect)
            elif index == len(self.body) - 1:
                screen.blit(self.tail, block_rect)
            else:
                previous_block = self.body[index + 1] - block
                next_block = self.body[index - 1] - block
                if previous_block.x == next_block.x:
                    screen.blit(self.body_vertical, block_rect)
                elif previous_block.y == next_block.y:
                    screen.blit(self.body_horizontal, block_rect)
                else:
                    if (previous_block.x == -1 and next_block.y == -1) or (previous_block.y == -1 and next_block.x == -1):
                        screen.blit(self.body_tl, block_rect)
                    elif (previous_block.x == -1 and next_block.y == 1) or (previous_block.y == 1 and next_block.x == -1):
                        screen.blit(self.body_bl, block_rect)
                    elif (previous_block.x == 1 and next_block.y == -1) or (previous_block.y == -1 and next_block.x == 1):
                        screen.blit(self.body_tr, block_rect)
                    elif (previous_block.x == 1 and next_block.y == 1) or (previous_block.y == 1 and next_block.x == 1):
                        screen.blit(self.body_br, block_rect)

    def update_head_graphics(self):
        head_relation = self.body[1] - self.body[0]
        if head_relation == Vector2(1, 0):
            self.head = self.head_left
        elif head_relation == Vector2(-1, 0):
            self.head = self.head_right
        elif head_relation == Vector2(0, 1):
            self.head = self.head_up
        elif head_relation == Vector2(0, -1):
            self.head = self.head_down

    def update_tail_graphics(self):
        tail_relation = self.body[-2] - self.body[-1]
        if tail_relation == Vector2(1, 0):
            self.tail = self.tail_left
        elif tail_relation == Vector2(-1, 0):
            self.tail = self.tail_right
        elif tail_relation == Vector2(0, 1):
            self.tail = self.tail_up
        elif tail_relation == Vector2(0, -1):
            self.tail = self.tail_down

    def move_snake(self):
        if self.new_block:
            body_copy = self.body[:]
            body_copy.insert(0, body_copy[0] + self.direction)
            self.body = body_copy[:]
            self.new_block = False
        else:
            body_copy = self.body[:-1]
            body_copy.insert(0, body_copy[0] + self.direction)
            self.body = body_copy[:]

    def add_block(self):
        self.new_block = True

    def play_crunch_sound(self):
        self.crunch_sound.play()

    def reset(self):
        self.body = [Vector2(5, 10), Vector2(4, 10), Vector2(3, 10)]
        self.direction = Vector2(0, 0)
        self.new_block = False


class FRUIT:
    def __init__(self):
        self.pos = Vector2(0, 0)
        self.randomize(set())

    def draw_fruit(self):
        fruit_rect = pygame.Rect(int(self.pos.x * cell_size), int(self.pos.y * cell_size), cell_size, cell_size)
        screen.blit(apple, fruit_rect)

    def randomize(self, occupied_cells):
        free_cells = [
            (x, y)
            for x in range(cell_number)
            for y in range(cell_number)
            if (x, y) not in occupied_cells
        ]
        if free_cells:
            self.x, self.y = random.choice(free_cells)
        else:
            self.x, self.y = 0, 0
        self.pos = Vector2(self.x, self.y)


class MAIN:
    def __init__(self):
        self.snake = SNAKE()
        self.fruit = FRUIT()
        self.logger = DataLogger("snake_dataset.csv")
        self.highscore_path = asset_path("highscore.txt")
        self.high_score = self._load_high_score()

        self.show_radars = True
        self.recording = True
        self.obstacles_enabled = False
        self.particles = []

        # إعدادات الذكاء الاصطناعي
        self.ai_model = None
        self.ai_model_name = "None"
        self.ai_mode = False
        self.safety_assist = True
        self.fast_ai_mode = False
        self.ai_best_score = 0
        self.load_ai_model()

        self.reset_game()

    def load_ai_model(self):
        model_path = asset_path("snake_ai_model.pkl")
        if joblib is None or not os.path.isfile(model_path):
            print("[تنبيه] لم يتم العثور على snake_ai_model.pkl — اللعب بوضع الإنسان فقط.")
            return
        try:
            payload = joblib.load(model_path)
            self.ai_model = payload["model"]
            self.ai_model_name = payload.get("model_name", "AI")
            print(f"[تم تحميل النموذج بنجاح] {self.ai_model_name} جاهز للعب (اضغط M لتفعيله).")
        except Exception as e:
            print(f"[خطأ في تحميل النموذج]: {e}")
            self.ai_model = None

    def toggle_ai_mode(self):
        if self.ai_model is None:
            return
        # حفظ بيانات اللعب البشري الجارية قبل التبديل
        if not self.ai_mode and self.recording and self.logger.buffer:
            self.logger.flush_game(self.score, drop_last_fatal=False)

        self.ai_mode = not self.ai_mode
        self.input_queue.clear()
        self.update_speed()

        # إذا كانت اللعبة متوقفة عند البداية وفعلنا AI تبدأ فوراً
        if self.ai_mode and self.game_over_state:
            self.reset_game()

    def predict_ai_action(self, features):
        # مؤشرات الخطر الفوري: أمام (5)، يمين (6)، يسار (7)
        dangers = {0: features[5], 1: features[6], 2: features[7]}

        if self.safety_assist and hasattr(self.ai_model, "predict_proba"):
            probs = self.ai_model.predict_proba([features])[0]
            classes = self.ai_model.classes_
            ranked = sorted(
                zip(probs, [int(c) for c in classes]),
                key=lambda item: item[0],
                reverse=True,
            )
            # اختيار أعلى حركة احتمالية بشرط ألا تكون اصطداماً فورياً
            for _, act in ranked:
                if dangers.get(act, 0.0) == 0.0:
                    return act
            return ranked[0][1]

        return int(self.ai_model.predict([features])[0])

    def _load_high_score(self):
        if os.path.isfile(self.highscore_path):
            try:
                return int(open(self.highscore_path, "r", encoding="utf-8").read().strip())
            except Exception:
                return 0
        return 0

    def _save_high_score(self):
        try:
            with open(self.highscore_path, "w", encoding="utf-8") as f:
                f.write(str(self.high_score))
        except Exception:
            pass

    def _build_obstacles(self):
        if not self.obstacles_enabled:
            return set()
        obs = set()
        blocks = [(3, 3), (15, 3), (3, 15), (15, 15)]
        for bx, by in blocks:
            for dx in range(2):
                for dy in range(2):
                    obs.add((bx + dx, by + dy))
        return obs

    def _occupied_set(self):
        occ = set((int(b.x), int(b.y)) for b in self.snake.body) | self.obstacles
        if hasattr(self, "golden_pos") and self.golden_pos is not None:
            occ.add((int(self.golden_pos.x), int(self.golden_pos.y)))
        return occ

    def reset_game(self):
        self.snake.reset()
        self.obstacles = self._build_obstacles()
        self.input_queue = deque(maxlen=2)
        self.score = 0
        self.apples_eaten = 0
        self.golden_pos = None
        self.golden_ticks = 0
        self.golden_max_ticks = 45

        self.paused = False
        self.game_over_state = False
        self.update_speed()

        self.fruit.randomize(self._occupied_set())
        self.last_rays = []
        self._refresh_rays()

    def queue_direction(self, new_dir):
        if self.ai_mode or self.game_over_state or self.paused:
            return
        if self.input_queue:
            ref_dir = self.input_queue[-1]
        elif self.snake.direction != Vector2(0, 0):
            ref_dir = self.snake.direction
        else:
            ref_dir = DIR_RIGHT

        if new_dir == ref_dir or new_dir == -ref_dir:
            return
        self.input_queue.append(new_dir)

    def _get_target_food(self):
        if self.golden_pos is None:
            return self.fruit.pos
        head = self.snake.body[0]
        d_norm = abs(self.fruit.pos.x - head.x) + abs(self.fruit.pos.y - head.y)
        d_gold = abs(self.golden_pos.x - head.x) + abs(self.golden_pos.y - head.y)
        return self.golden_pos if d_gold <= d_norm + 3 else self.fruit.pos

    def extract_state_and_rays(self, facing_dir):
        head = self.snake.body[0]
        body_to_check = self.snake.body[1:] if self.snake.new_block else self.snake.body[1:-1]
        blocked = set((int(b.x), int(b.y)) for b in body_to_check) | self.obstacles

        dir_idx = DIRS.index(facing_dir)
        d_front = DIRS[dir_idx]
        d_right = DIRS[(dir_idx + 1) % 4]
        d_left = DIRS[(dir_idx - 1) % 4]
        d_fr = d_front + d_right
        d_fl = d_front + d_left

        ray_dirs = [d_front, d_right, d_left, d_fr, d_fl]
        ray_dists = []
        ray_visuals = []

        for rd in ray_dirs:
            steps = 0
            cx, cy = int(head.x), int(head.y)
            rdx, rdy = int(rd.x), int(rd.y)
            while steps < MAX_RAY_DIST:
                nx, ny = cx + rdx, cy + rdy
                if not (0 <= nx < cell_number and 0 <= ny < cell_number) or (nx, ny) in blocked:
                    break
                cx, cy = nx, ny
                steps += 1
            norm_d = steps / float(MAX_RAY_DIST)
            ray_dists.append(norm_d)
            end_x = (cx + 0.5 + rdx * 0.4) * cell_size
            end_y = (cy + 0.5 + rdy * 0.4) * cell_size
            ray_visuals.append((norm_d, (end_x, end_y)))

        danger_front = 1.0 if ray_dists[0] == 0.0 else 0.0
        danger_right = 1.0 if ray_dists[1] == 0.0 else 0.0
        danger_left = 1.0 if ray_dists[2] == 0.0 else 0.0

        target = self._get_target_food()
        vx = target.x - head.x
        vy = target.y - head.y
        food_rel_front = (vx * d_front.x + vy * d_front.y) / float(cell_number)
        food_rel_right = (vx * d_right.x + vy * d_right.y) / float(cell_number)
        snake_len_norm = len(self.snake.body) / float(cell_number * cell_number)

        features = (
            ray_dists
            + [danger_front, danger_right, danger_left, food_rel_front, food_rel_right, snake_len_norm]
        )
        return features, ray_visuals

    def _refresh_rays(self):
        facing = self.snake.direction if self.snake.direction != Vector2(0, 0) else DIR_RIGHT
        _, self.last_rays = self.extract_state_and_rays(facing)

    def spawn_particles(self, grid_pos, color, count=16):
        px = (grid_pos.x + 0.5) * cell_size
        py = (grid_pos.y + 0.5) * cell_size
        for _ in range(count):
            self.particles.append(Particle(px, py, color))

    def update_speed(self):
        if self.ai_mode and self.fast_ai_mode:
            new_speed = 40
        else:
            new_speed = max(75, 145 - self.score * 2)
        self.current_speed_ms = new_speed
        pygame.time.set_timer(SCREEN_UPDATE, self.current_speed_ms)

    def update(self):
        if self.game_over_state or self.paused:
            return

        # في وضع الإنسان: ننتظر أول ضغطة زر
        if not self.ai_mode and self.snake.direction == Vector2(0, 0) and not self.input_queue:
            return

        prev_dir = self.snake.direction if self.snake.direction != Vector2(0, 0) else DIR_RIGHT
        features, _ = self.extract_state_and_rays(prev_dir)

        if self.ai_mode and self.ai_model is not None:
            action = self.predict_ai_action(features)
            old_idx = DIRS.index(prev_dir)
            if action == 0:
                new_dir = DIRS[old_idx]
            elif action == 1:
                new_dir = DIRS[(old_idx + 1) % 4]
            else:
                new_dir = DIRS[(old_idx - 1) % 4]
        else:
            if self.input_queue:
                new_dir = self.input_queue.popleft()
            else:
                new_dir = prev_dir

            diff = (DIRS.index(new_dir) - DIRS.index(prev_dir)) % 4
            action = 0 if diff == 0 else (1 if diff == 1 else 2)

            # نسجل فقط عندما يلعب الإنسان حتى لا نلوّث البيانات
            if self.recording:
                self.logger.add_step(features, action)

        self.snake.direction = new_dir
        self.snake.move_snake()
        self.check_collision()
        self.check_fail()

        if self.golden_pos is not None and not self.game_over_state:
            self.golden_ticks -= 1
            if self.golden_ticks <= 0:
                self.golden_pos = None

        if not self.game_over_state:
            self._refresh_rays()

    def check_collision(self):
        head = self.snake.body[0]

        if self.fruit.pos == head:
            self.score += 1
            self.apples_eaten += 1
            self.snake.add_block()
            self.snake.play_crunch_sound()
            self.spawn_particles(head, (235, 65, 65), count=16)

            occ = self._occupied_set()
            self.fruit.randomize(occ)

            if self.apples_eaten % 5 == 0 and self.golden_pos is None:
                occ.add((int(self.fruit.pos.x), int(self.fruit.pos.y)))
                free = [
                    (x, y)
                    for x in range(cell_number)
                    for y in range(cell_number)
                    if (x, y) not in occ
                ]
                if free:
                    gx, gy = random.choice(free)
                    self.golden_pos = Vector2(gx, gy)
                    self.golden_ticks = self.golden_max_ticks

            self.update_speed()
            self._update_records()

        elif self.golden_pos is not None and self.golden_pos == head:
            self.score += 3
            self.snake.add_block()
            self.snake.play_crunch_sound()
            self.spawn_particles(head, (255, 210, 45), count=26)
            self.golden_pos = None
            self.golden_ticks = 0
            self.update_speed()
            self._update_records()

    def _update_records(self):
        if self.ai_mode:
            if self.score > self.ai_best_score:
                self.ai_best_score = self.score
        else:
            if self.score > self.high_score:
                self.high_score = self.score
                self._save_high_score()

    def check_fail(self):
        head = self.snake.body[0]
        hit_wall = not (0 <= head.x < cell_number and 0 <= head.y < cell_number)
        hit_obstacle = (int(head.x), int(head.y)) in self.obstacles
        hit_body = any(block == head for block in self.snake.body[1:])

        if hit_wall or hit_obstacle or hit_body:
            self.game_over()

    def game_over(self):
        self.game_over_state = True
        self.spawn_particles(self.snake.body[0], (240, 60, 60), count=30)
        self._update_records()
        if not self.ai_mode and self.recording:
            self.logger.flush_game(self.score, drop_last_fatal=True)

    def update_particles(self):
        for p in self.particles:
            p.update()
        self.particles = [p for p in self.particles if p.life > 0]

    def draw_elements(self):
        self.draw_grass()
        self.draw_obstacles()
        self.fruit.draw_fruit()
        self.draw_golden_fruit()
        if self.show_radars and not self.game_over_state:
            self.draw_radars()
        self.snake.draw_snake()
        for p in self.particles:
            p.draw(screen)
        self.draw_hud()

        if not self.ai_mode and self.snake.direction == Vector2(0, 0) and not self.game_over_state:
            self.draw_overlay("SNAKE AI", "Arrows/WASD: Play  |  Press M: Watch AI Play")
        elif self.paused:
            self.draw_overlay("PAUSED", "Press P to Resume")
        elif self.game_over_state:
            who = "AI" if self.ai_mode else "HUMAN"
            self.draw_overlay(f"GAME OVER ({who})", f"Score: {self.score}  |  Press SPACE to Restart")

    def draw_grass(self):
        grass_color = (167, 209, 61)
        for row in range(cell_number):
            for col in range(cell_number):
                if (row + col) % 2 == 0:
                    grass_rect = pygame.Rect(col * cell_size, row * cell_size, cell_size, cell_size)
                    pygame.draw.rect(screen, grass_color, grass_rect)

    def draw_obstacles(self):
        for ox, oy in self.obstacles:
            outer = pygame.Rect(ox * cell_size + 2, oy * cell_size + 2, cell_size - 4, cell_size - 4)
            inner = pygame.Rect(ox * cell_size + 6, oy * cell_size + 6, cell_size - 12, cell_size - 12)
            pygame.draw.rect(screen, (72, 84, 62), outer)
            pygame.draw.rect(screen, (108, 122, 95), inner)
            pygame.draw.rect(screen, (45, 55, 38), outer, 2)

    def draw_golden_fruit(self):
        if self.golden_pos is None:
            return
        cx = int((self.golden_pos.x + 0.5) * cell_size)
        cy = int((self.golden_pos.y + 0.5) * cell_size)
        pygame.draw.circle(screen, (255, 225, 90), (cx, cy), cell_size // 2 - 2)
        pygame.draw.circle(screen, (245, 175, 20), (cx, cy), cell_size // 2 - 6)
        pygame.draw.circle(screen, (255, 250, 200), (cx - 4, cy - 4), 4)

        ratio = max(0.0, self.golden_ticks / float(self.golden_max_ticks))
        bar_x = int(self.golden_pos.x * cell_size + 4)
        bar_y = int((self.golden_pos.y + 1) * cell_size - 6)
        bar_w = cell_size - 8
        pygame.draw.rect(screen, (50, 50, 50), pygame.Rect(bar_x, bar_y, bar_w, 4))
        pygame.draw.rect(screen, (255, 215, 40), pygame.Rect(bar_x, bar_y, int(bar_w * ratio), 4))

    def draw_radars(self):
        head = self.snake.body[0]
        hx = int((head.x + 0.5) * cell_size)
        hy = int((head.y + 0.5) * cell_size)
        for norm_d, (ex, ey) in self.last_rays:
            if norm_d > 0.35:
                col = (35, 150, 75)
            elif norm_d > 0.12:
                col = (230, 145, 20)
            else:
                col = (220, 45, 45)
            pygame.draw.line(screen, col, (hx, hy), (int(ex), int(ey)), 2)
            pygame.draw.circle(screen, col, (int(ex), int(ey)), 4)

    def draw_hud(self):
        # بطاقة النقاط وأعلى نتيجة (مثبتة بدقة داخل الحافة اليمنى دون قص)
        best_val = self.ai_best_score if self.ai_mode else self.high_score
        best_label = "AI Best" if self.ai_mode else "Best"
        score_text = f"{self.score} ({best_label}: {best_val})"
        score_surface = small_font.render(score_text, True, (56, 74, 12))

        pad = 10
        box_w = apple.get_width() + score_surface.get_width() + pad * 3
        box_h = max(apple.get_height(), score_surface.get_height()) + 8
        bg_rect = pygame.Rect(
            cell_number * cell_size - box_w - 12,
            cell_number * cell_size - box_h - 12,
            box_w,
            box_h,
        )
        apple_rect = apple.get_rect(midleft=(bg_rect.left + pad, bg_rect.centery))
        score_rect = score_surface.get_rect(midleft=(apple_rect.right + pad, bg_rect.centery))

        pygame.draw.rect(screen, (167, 209, 61), bg_rect)
        screen.blit(apple, apple_rect)
        screen.blit(score_surface, score_rect)
        pygame.draw.rect(screen, (56, 74, 12), bg_rect, 2)

        # شريط الحالة العلوي (يوضح الوضع الحالي والاختصارات)
        info_bg = pygame.Rect(10, 10, cell_number * cell_size - 20, 54)
        pygame.draw.rect(screen, (167, 209, 61), info_bg)
        pygame.draw.rect(screen, (56, 74, 12), info_bg, 2)

        if self.ai_mode:
            safe_str = "ON" if self.safety_assist else "OFF"
            fast_str = "FAST" if self.fast_ai_mode else "NORMAL"
            status_txt = f"MODE: AI ({self.ai_model_name}) | Safe: {safe_str} | Speed: {fast_str}"
            status_col = (18, 82, 175)
        else:
            saved_count = self.logger.total_saved + len(self.logger.buffer)
            rec_str = "REC: ON" if self.recording else "REC: OFF"
            status_txt = f"MODE: HUMAN | {rec_str} | Samples: {saved_count}"
            status_col = (195, 30, 30) if self.recording else (56, 74, 12)

        top_surf = small_font.render(status_txt, True, status_col)
        obs_state = "ON" if self.obstacles_enabled else "OFF"
        ray_state = "ON" if self.show_radars else "OFF"
        keys_txt = f"M: AI/Human | S: Safe | F: Speed | R: Radar({ray_state}) | O: Walls({obs_state}) | P: Pause"
        keys_surf = tiny_font.render(keys_txt, True, (46, 64, 15))

        screen.blit(top_surf, (20, 14))
        screen.blit(keys_surf, (20, 39))

    def draw_overlay(self, title, subtitle):
        overlay = pygame.Surface((cell_number * cell_size, cell_number * cell_size), pygame.SRCALPHA)
        overlay.fill((20, 32, 12, 165))
        screen.blit(overlay, (0, 0))

        t1 = title_font.render(title, True, (245, 252, 235))
        t2 = game_font.render(subtitle, True, (220, 240, 185))
        cx = (cell_number * cell_size) // 2
        cy = (cell_number * cell_size) // 2
        screen.blit(t1, (cx - t1.get_width() // 2, cy - 45))
        screen.blit(t2, (cx - t2.get_width() // 2, cy + 15))


pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.init()
cell_size = 40
cell_number = 20
screen = pygame.display.set_mode((cell_number * cell_size, cell_number * cell_size))
pygame.display.set_caption("Snake AI Edition — Human & AI Mode")
clock = pygame.time.Clock()

apple = pygame.image.load(asset_path("Graphics/apple.png")).convert_alpha()
font_file = asset_path("Font/PoetsenOne-Regular.ttf")
title_font = pygame.font.Font(font_file, 48)
game_font = pygame.font.Font(font_file, 22)
small_font = pygame.font.Font(font_file, 17)
tiny_font = pygame.font.Font(font_file, 14)

SCREEN_UPDATE = pygame.USEREVENT
pygame.time.set_timer(SCREEN_UPDATE, 145)

main_game = MAIN()

try:
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                if not main_game.ai_mode and main_game.recording and main_game.logger.buffer:
                    main_game.logger.flush_game(main_game.score, drop_last_fatal=False)
                pygame.quit()
                sys.exit()
            if event.type == SCREEN_UPDATE:
                main_game.update()
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_UP, pygame.K_w):
                    main_game.queue_direction(DIR_UP)
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    main_game.queue_direction(DIR_RIGHT)
                elif event.key in (pygame.K_DOWN, pygame.K_s) and not main_game.ai_mode:
                    main_game.queue_direction(DIR_DOWN)
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    main_game.queue_direction(DIR_LEFT)
                elif event.key == pygame.K_SPACE and main_game.game_over_state:
                    main_game.reset_game()
                elif event.key == pygame.K_m:
                    main_game.toggle_ai_mode()
                elif event.key == pygame.K_s and main_game.ai_mode:
                    main_game.safety_assist = not main_game.safety_assist
                elif event.key == pygame.K_f and main_game.ai_mode:
                    main_game.fast_ai_mode = not main_game.fast_ai_mode
                    main_game.update_speed()
                elif event.key == pygame.K_p and not main_game.game_over_state:
                    main_game.paused = not main_game.paused
                elif event.key == pygame.K_r:
                    main_game.show_radars = not main_game.show_radars
                elif event.key == pygame.K_t and not main_game.ai_mode:
                    main_game.recording = not main_game.recording
                elif event.key == pygame.K_o:
                    main_game.obstacles_enabled = not main_game.obstacles_enabled
                    if not main_game.ai_mode and main_game.recording and main_game.logger.buffer:
                        main_game.logger.flush_game(main_game.score, drop_last_fatal=False)
                    main_game.reset_game()

        main_game.update_particles()
        screen.fill((175, 215, 70))
        main_game.draw_elements()
        pygame.display.update()
        clock.tick(60)
finally:
    if not main_game.ai_mode and main_game.recording and main_game.logger.buffer:
        main_game.logger.flush_game(main_game.score, drop_last_fatal=False)