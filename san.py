import arcade
import copy
import math
from typing import List, Tuple, Optional

# Constants
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 800
SCREEN_TITLE = "Santorini"
GRID_SIZE = 5
TILE_SIZE = 120
BOARD_OFFSET_X = 300
BOARD_OFFSET_Y = 300

# Colors - Greek marble-blue theme
BACKGROUND_COLOR = (240, 248, 255)
TILE_BASE_COLOR = (176, 224, 230)
TILE_LEVEL_1 = (135, 206, 250)
TILE_LEVEL_2 = (100, 180, 220)
TILE_LEVEL_3 = (70, 150, 200)
TILE_LEVEL_4 = (50, 120, 180)
PLAYER_1_COLOR = (30, 144, 255)  # Blue
PLAYER_2_COLOR = (255, 215, 0)   # Gold
SELECTED_COLOR = (255, 100, 100)
VALID_MOVE_COLOR = (144, 238, 144)
TEXT_COLOR = (25, 25, 112)

class Worker:
    """Represents a worker piece on the board"""
    def __init__(self, player_id: int, row: int, col: int):
        self.player_id = player_id
        self.row = row
        self.col = col
        self.x = 0.0
        self.y = 0.0
        self.target_x = 0.0
        self.target_y = 0.0
        self.animating = False

class GameState:
    """Represents the complete game state"""
    def __init__(self):
        self.board = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        self.workers = []
        self.current_player = 1
        self.game_phase = "placement"  # placement, move, build
        self.workers_placed = 0
        self.selected_worker = None
        self.move_made = False
        self.moved_worker = None  # Track which worker moved this turn
        
    def add_worker(self, player_id: int, row: int, col: int) -> bool:
        """Add a worker during placement phase"""
        if self.board[row][col] != 0:
            return False
        if any(w.row == row and w.col == col for w in self.workers):
            return False
        
        worker = Worker(player_id, row, col)
        self.workers.append(worker)
        self.workers_placed += 1
        
        if self.workers_placed == 4:
            self.game_phase = "move"
            self.current_player = 1
        else:
            self.current_player = 2 if self.current_player == 1 else 1
        
        return True
    
    def get_worker_at(self, row: int, col: int) -> Optional[Worker]:
        """Get worker at a specific position"""
        for worker in self.workers:
            if worker.row == row and worker.col == col:
                return worker
        return None
    
    def get_valid_moves(self, worker: Worker) -> List[Tuple[int, int]]:
        """Get valid moves for a worker"""
        valid_moves = []
        current_height = self.board[worker.row][worker.col]
        
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                
                new_row = worker.row + dr
                new_col = worker.col + dc
                
                if not (0 <= new_row < GRID_SIZE and 0 <= new_col < GRID_SIZE):
                    continue
                
                if self.get_worker_at(new_row, new_col) is not None:
                    continue
                
                new_height = self.board[new_row][new_col]
                
                if new_height == 4:  # Dome
                    continue
                
                if new_height > current_height + 1:
                    continue
                
                valid_moves.append((new_row, new_col))
        
        return valid_moves
    
    def apply_move(self, worker: Worker, new_row: int, new_col: int) -> bool:
        """Move a worker to a new position"""
        if (new_row, new_col) not in self.get_valid_moves(worker):
            return False
        
        # Check if player reached level 3 (winning condition)
        old_height = self.board[worker.row][worker.col]
        new_height = self.board[new_row][new_col]
        
        worker.row = new_row
        worker.col = new_col
        self.move_made = True
        self.moved_worker = worker
        
        # Win condition: moved from level 2 to level 3
        if old_height == 2 and new_height == 3:
            return True  # Signal win
        
        return False  # No win
    
    def get_valid_builds(self, worker: Worker) -> List[Tuple[int, int]]:
        """Get valid build positions for a worker"""
        valid_builds = []
        
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                
                new_row = worker.row + dr
                new_col = worker.col + dc
                
                if not (0 <= new_row < GRID_SIZE and 0 <= new_col < GRID_SIZE):
                    continue
                
                if self.get_worker_at(new_row, new_col) is not None:
                    continue
                
                if self.board[new_row][new_col] >= 4:
                    continue
                
                valid_builds.append((new_row, new_col))
        
        return valid_builds
    
    def apply_build(self, worker: Worker, row: int, col: int) -> bool:
        """Build at a position adjacent to the worker"""
        if (row, col) not in self.get_valid_builds(worker):
            return False
        
        self.board[row][col] += 1
        self.move_made = False
        self.selected_worker = None
        self.moved_worker = None
        self.current_player = 2 if self.current_player == 1 else 1
        return True
    
    def is_win(self, player_id: int) -> bool:
        """Check if a player has won (any worker on level 3)"""
        for worker in self.workers:
            if worker.player_id == player_id:
                if self.board[worker.row][worker.col] == 3:
                    return True
        return False
    
    def has_valid_moves(self, player_id: int) -> bool:
        """Check if a player has any valid moves"""
        for worker in self.workers:
            if worker.player_id == player_id:
                if len(self.get_valid_moves(worker)) > 0:
                    return True
        return False
    
    def clone(self) -> 'GameState':
        """Create a deep copy of the game state"""
        new_state = GameState()
        new_state.board = copy.deepcopy(self.board)
        new_state.workers = []
        
        for worker in self.workers:
            new_worker = Worker(worker.player_id, worker.row, worker.col)
            new_state.workers.append(new_worker)
        
        new_state.current_player = self.current_player
        new_state.game_phase = self.game_phase
        new_state.workers_placed = self.workers_placed
        new_state.move_made = self.move_made
        
        return new_state

class AIPlayer:
    """AI player using Minimax with Alpha-Beta Pruning"""
    def __init__(self, player_id: int, depth: int = 2):
        self.player_id = player_id
        self.depth = depth
    
    def evaluate(self, state: GameState) -> float:
        """Evaluate the game state with heuristics"""
        score = 0.0
        
        opponent_id = 2 if self.player_id == 1 else 1
        
        # Check for immediate win/loss
        if state.is_win(self.player_id):
            return 10000.0
        if state.is_win(opponent_id):
            return -10000.0
        
        # Check if opponent has no moves (we win)
        if not state.has_valid_moves(opponent_id):
            return 10000.0
        if not state.has_valid_moves(self.player_id):
            return -10000.0
        
        my_workers = [w for w in state.workers if w.player_id == self.player_id]
        opp_workers = [w for w in state.workers if w.player_id == opponent_id]
        
        # Height advantage (weight 10)
        for worker in my_workers:
            height = state.board[worker.row][worker.col]
            score += height * 10
        
        for worker in opp_workers:
            height = state.board[worker.row][worker.col]
            score -= height * 10
        
        # Proximity to level 3 (weight 50) - critical for winning
        for worker in my_workers:
            if state.board[worker.row][worker.col] == 2:
                # Check if can reach level 3
                for move in state.get_valid_moves(worker):
                    if state.board[move[0]][move[1]] == 3:
                        score += 50
        
        for worker in opp_workers:
            if state.board[worker.row][worker.col] == 2:
                for move in state.get_valid_moves(worker):
                    if state.board[move[0]][move[1]] == 3:
                        score -= 50
        
        # Blocking opponent's level 2 workers (weight 30)
        for worker in opp_workers:
            if state.board[worker.row][worker.col] == 2:
                level3_accessible = False
                for move in state.get_valid_moves(worker):
                    if state.board[move[0]][move[1]] == 3:
                        level3_accessible = True
                        break
                if not level3_accessible:
                    score += 30
        
        # Center control (weight 2)
        center = GRID_SIZE / 2.0
        for worker in my_workers:
            dist = abs(worker.row - center) + abs(worker.col - center)
            score += (GRID_SIZE - dist) * 2
        
        for worker in opp_workers:
            dist = abs(worker.row - center) + abs(worker.col - center)
            score -= (GRID_SIZE - dist) * 2
        
        # Mobility (weight 1)
        for worker in my_workers:
            score += len(state.get_valid_moves(worker)) * 1
        
        for worker in opp_workers:
            score -= len(state.get_valid_moves(worker)) * 1
        
        return score
    
    def minimax(self, state: GameState, depth: int, alpha: float, beta: float, 
                maximizing: bool) -> Tuple[float, Optional[Tuple]]:
        """Minimax with alpha-beta pruning"""
        # Terminal conditions
        if state.is_win(self.player_id):
            return 10000.0 + depth * 100, None  # Prefer faster wins
        if state.is_win(1 if self.player_id == 2 else 2):
            return -10000.0 - depth * 100, None  # Avoid slower losses
        
        if depth == 0:
            return self.evaluate(state), None
        
        current_player = state.current_player
        if not state.has_valid_moves(current_player):
            # Current player loses
            if current_player == self.player_id:
                return -10000.0 - depth * 100, None
            else:
                return 10000.0 + depth * 100, None
        
        best_action = None
        
        if maximizing:
            max_eval = float('-inf')
            workers = [w for w in state.workers if w.player_id == self.player_id]
            
            for worker in workers:
                moves = state.get_valid_moves(worker)
                if not moves:
                    continue
                    
                for move in moves:
                    # Create state after move
                    move_state = state.clone()
                    move_worker = None
                    for w in move_state.workers:
                        if w.player_id == worker.player_id and w.row == worker.row and w.col == worker.col:
                            move_worker = w
                            break
                    
                    if move_worker is None:
                        continue
                    
                    won = move_state.apply_move(move_worker, move[0], move[1])
                    
                    # Check for immediate win
                    if won or move_state.is_win(self.player_id):
                        return 10000.0 + depth * 100, (worker, move, None)
                    
                    builds = move_state.get_valid_builds(move_worker)
                    if not builds:
                        continue
                    
                    for build in builds:
                        # Create state after build
                        build_state = move_state.clone()
                        build_worker = None
                        for w in build_state.workers:
                            if w.player_id == move_worker.player_id and w.row == move_worker.row and w.col == move_worker.col:
                                build_worker = w
                                break
                        
                        if build_worker is None:
                            continue
                        
                        build_state.apply_build(build_worker, build[0], build[1])
                        
                        eval_score, _ = self.minimax(build_state, depth - 1, alpha, beta, False)
                        
                        if eval_score > max_eval:
                            max_eval = eval_score
                            best_action = (worker, move, build)
                        
                        alpha = max(alpha, eval_score)
                        if beta <= alpha:
                            break
                    
                    if beta <= alpha:
                        break
                
                if beta <= alpha:
                    break
            
            return max_eval, best_action
        else:
            min_eval = float('inf')
            opponent_id = 2 if self.player_id == 1 else 1
            workers = [w for w in state.workers if w.player_id == opponent_id]
            
            for worker in workers:
                moves = state.get_valid_moves(worker)
                if not moves:
                    continue
                    
                for move in moves:
                    # Create state after move
                    move_state = state.clone()
                    move_worker = None
                    for w in move_state.workers:
                        if w.player_id == worker.player_id and w.row == worker.row and w.col == worker.col:
                            move_worker = w
                            break
                    
                    if move_worker is None:
                        continue
                    
                    won = move_state.apply_move(move_worker, move[0], move[1])
                    
                    # Check for opponent win
                    if won or move_state.is_win(opponent_id):
                        return -10000.0 - depth * 100, (worker, move, None)
                    
                    builds = move_state.get_valid_builds(move_worker)
                    if not builds:
                        continue
                    
                    for build in builds:
                        # Create state after build
                        build_state = move_state.clone()
                        build_worker = None
                        for w in build_state.workers:
                            if w.player_id == move_worker.player_id and w.row == move_worker.row and w.col == move_worker.col:
                                build_worker = w
                                break
                        
                        if build_worker is None:
                            continue
                        
                        build_state.apply_build(build_worker, build[0], build[1])
                        
                        eval_score, _ = self.minimax(build_state, depth - 1, alpha, beta, True)
                        
                        if eval_score < min_eval:
                            min_eval = eval_score
                            best_action = (worker, move, build)
                        
                        beta = min(beta, eval_score)
                        if beta <= alpha:
                            break
                    
                    if beta <= alpha:
                        break
                
                if beta <= alpha:
                    break
            
            return min_eval, best_action
    
    def get_best_move(self, state: GameState) -> Optional[Tuple]:
        """Get the best move using minimax"""
        _, best_action = self.minimax(state, self.depth, float('-inf'), 
                                      float('inf'), True)
        return best_action

class MenuView(arcade.View):
    """Main menu view"""
    def __init__(self):
        super().__init__()
        self.setup()
    
    def setup(self):
        arcade.set_background_color(BACKGROUND_COLOR)
    
    def on_draw(self):
        self.clear()
        
        # Title
        arcade.draw_text("SANTORINI", SCREEN_WIDTH // 2, SCREEN_HEIGHT - 200,
                        TEXT_COLOR, font_size=60, anchor_x="center", bold=True)
        
        arcade.draw_text("A Greek Island Building Game", SCREEN_WIDTH // 2, 
                        SCREEN_HEIGHT - 260, TEXT_COLOR, font_size=20, 
                        anchor_x="center")
        
        # Human vs AI button
        arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 80,
                                     300, 60, PLAYER_1_COLOR)
        arcade.draw_text("Human vs AI", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 80,
                        arcade.color.WHITE, font_size=24, anchor_x="center",
                        anchor_y="center", bold=True)
        
        # Instructions
        instructions = [
            "Rules:",
            "1. Place 2 workers each (Blue goes first)",
            "2. Move a worker to adjacent square (max +1 level)",
            "3. Build adjacent to moved worker",
            "4. Win by reaching level 3!",
            "5. Lose if you can't move"
        ]
        
        y_pos = 280
        for line in instructions:
            arcade.draw_text(line, SCREEN_WIDTH // 2, y_pos, TEXT_COLOR,
                           font_size=16, anchor_x="center")
            y_pos -= 30
    
    def on_mouse_press(self, x, y, button, modifiers):
        # Check Human vs AI button
        if (SCREEN_WIDTH // 2 - 150 < x < SCREEN_WIDTH // 2 + 150 and
            SCREEN_HEIGHT // 2 + 50 < y < SCREEN_HEIGHT // 2 + 110):
            game_view = GameView("human_vs_ai")
            self.window.show_view(game_view)

class GameView(arcade.View):
    """Main game view"""
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.state = GameState()
        self.ai_player = AIPlayer(2, depth=2)
        
        self.selected_tile = None
        self.valid_moves = []
        self.valid_builds = []
        self.animating = False
        self.ai_thinking = False
        self.ai_delay = 0
        self.winner = None
        
        arcade.set_background_color(BACKGROUND_COLOR)
    
    def on_show_view(self):
        """Called when view is shown"""
        arcade.schedule(self.update_animation, 1/60)
    
    def on_hide_view(self):
        """Called when view is hidden"""
        arcade.unschedule(self.update_animation)
    
    def update_animation(self, delta_time):
        """Update worker animations"""
        if self.winner:
            return
        
        # Update worker positions
        any_animating = False
        for worker in self.state.workers:
            if worker.animating:
                dx = worker.target_x - worker.x
                dy = worker.target_y - worker.y
                dist = math.sqrt(dx*dx + dy*dy)
                
                if dist < 5:
                    worker.x = worker.target_x
                    worker.y = worker.target_y
                    worker.animating = False
                else:
                    speed = 10
                    worker.x += (dx / dist) * speed
                    worker.y += (dy / dist) * speed
                    any_animating = True
        
        self.animating = any_animating
        
        # AI thinking delay
        if self.ai_thinking:
            self.ai_delay -= delta_time
            if self.ai_delay <= 0:
                self.ai_thinking = False
                self.ai_delay = 0
                if self.state.game_phase == "placement":
                    self.ai_place_worker()
                else:
                    self.execute_ai_move()
    
    def ai_place_worker(self):
        """AI places a worker during placement phase"""
        import random
        placed = False
        attempts = 0
        while not placed and attempts < 100:
            row = random.randint(0, GRID_SIZE - 1)
            col = random.randint(0, GRID_SIZE - 1)
            placed = self.state.add_worker(self.state.current_player, row, col)
            attempts += 1
        
        if placed:
            worker = self.state.workers[-1]
            self.update_worker_position(worker)
    
    def trigger_ai_move(self):
        """Start AI thinking"""
        if self.state.current_player == 2:
            self.ai_thinking = True
            self.ai_delay = 0.5
    
    def execute_ai_move(self):
        """Execute the AI's move"""
        action = self.ai_player.get_best_move(self.state)
        
        if action is None:
            # AI has no moves, player wins
            self.winner = 1
            return
        
        worker, move, build = action
        
        # Find the actual worker object in current state
        actual_worker = None
        for w in self.state.workers:
            if w.player_id == worker.player_id and w.row == worker.row and w.col == worker.col:
                actual_worker = w
                break
        
        if actual_worker is None:
            self.winner = 1
            return
        
        # Execute move phase
        if move is not None:
            won = self.state.apply_move(actual_worker, move[0], move[1])
            self.animate_worker(actual_worker)
            
            # Check for win
            if won or self.state.is_win(2):
                self.winner = 2
                return
        
        # Execute build phase
        if build is not None:
            self.state.apply_build(actual_worker, build[0], build[1])
            
            # Check if player can move
            if not self.state.has_valid_moves(1):
                self.winner = 2
    
    def get_tile_center(self, row: int, col: int) -> Tuple[float, float]:
        """Get the screen coordinates for a tile center"""
        x = 100 + col * 100
        y = 100 + row * 100
        return x, y
    
    def get_tile_from_mouse(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Convert mouse coordinates to tile coordinates"""
        col = int((x - 50) // 100)
        row = int((y - 50) // 100)
        
        if 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE:
            return (row, col)
        return None
    
    def update_worker_position(self, worker: Worker):
        """Update worker's visual position"""
        x, y = self.get_tile_center(worker.row, worker.col)
        height = self.state.board[worker.row][worker.col]
        y += height * 8
        
        worker.x = x
        worker.y = y
        worker.target_x = x
        worker.target_y = y
    
    def animate_worker(self, worker: Worker):
        """Animate worker movement"""
        x, y = self.get_tile_center(worker.row, worker.col)
        height = self.state.board[worker.row][worker.col]
        y += height * 8
        
        worker.target_x = x
        worker.target_y = y
        worker.animating = True
        self.animating = True
    
    def on_draw(self):
        self.clear()
        
        # Draw board
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                self.draw_tile(row, col)
        
        # Draw workers
        for worker in self.state.workers:
            if worker.x == 0 and worker.y == 0:
                self.update_worker_position(worker)
            self.draw_worker(worker)
        
        # Draw UI
        self.draw_ui()
    
    def draw_tile(self, row: int, col: int):
        """Draw a tile"""
        x, y = self.get_tile_center(row, col)
        height = self.state.board[row][col]
        
        # Base tile color based on height
        if height == 0:
            color = TILE_BASE_COLOR
        elif height == 1:
            color = TILE_LEVEL_1
        elif height == 2:
            color = TILE_LEVEL_2
        elif height == 3:
            color = TILE_LEVEL_3
        else:
            color = TILE_LEVEL_4
        
        # Draw the tile
        arcade.draw_rectangle_filled(x, y, 90, 90, color)
        arcade.draw_rectangle_outline(x, y, 90, 90, (0, 0, 0), 2)
        
        # Draw height indicator
        if height > 0 and height < 4:
            arcade.draw_text(str(height), x, y, (0, 0, 0), font_size=20, 
                           anchor_x="center", anchor_y="center", bold=True)
        elif height == 4:
            arcade.draw_text("D", x, y, (255, 255, 255), font_size=20, 
                           anchor_x="center", anchor_y="center", bold=True)
        
        # Highlight selected tile or valid moves/builds
        if self.selected_tile == (row, col):
            arcade.draw_rectangle_outline(x, y, 90, 90, SELECTED_COLOR, 5)
        elif (row, col) in self.valid_moves or (row, col) in self.valid_builds:
            arcade.draw_rectangle_outline(x, y, 90, 90, VALID_MOVE_COLOR, 4)
    
    def draw_worker(self, worker: Worker):
        """Draw a worker piece"""
        color = PLAYER_1_COLOR if worker.player_id == 1 else PLAYER_2_COLOR
        
        # Draw shadow
        arcade.draw_circle_filled(worker.x, worker.y - 3, 16, (0, 0, 0, 50))
        
        # Draw worker
        arcade.draw_circle_filled(worker.x, worker.y, 16, color)
        arcade.draw_circle_outline(worker.x, worker.y, 16, (0, 0, 0), 2)
        
        # Draw player number
        arcade.draw_text(str(worker.player_id), worker.x, worker.y - 5, 
                        (255, 255, 255), font_size=12, anchor_x="center", 
                        anchor_y="center", bold=True)
    
    def draw_ui(self):
        """Draw UI elements"""
        if self.winner:
            # Victory screen
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2,
                                        500, 300, (255, 255, 255, 240))
            arcade.draw_rectangle_outline(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2,
                                         500, 300, TEXT_COLOR, 3)
            
            winner_name = "Blue (You)" if self.winner == 1 else "Gold (AI)"
            arcade.draw_text(f"{winner_name} Wins!", SCREEN_WIDTH // 2, 
                           SCREEN_HEIGHT // 2 + 70, TEXT_COLOR, font_size=42,
                           anchor_x="center", bold=True)
            
            # Restart button
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 20,
                                        200, 50, PLAYER_1_COLOR)
            arcade.draw_text("Restart", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 20,
                           arcade.color.WHITE, font_size=20, anchor_x="center",
                           anchor_y="center", bold=True)
            
            # Menu button
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 90,
                                        200, 50, PLAYER_2_COLOR)
            arcade.draw_text("Main Menu", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 90,
                           TEXT_COLOR, font_size=20, anchor_x="center",
                           anchor_y="center", bold=True)
        else:
            # Current player and phase
            if self.state.game_phase == "placement":
                if self.state.current_player == 1:
                    phase_text = f"Place your worker #{(self.state.workers_placed // 2) + 1}"
                else:
                    phase_text = f"AI placing worker..."
            elif self.state.move_made:
                if self.state.current_player == 1:
                    phase_text = "Your turn: BUILD adjacent to moved worker"
                else:
                    phase_text = "AI's turn: Building..."
            else:
                if self.state.current_player == 1:
                    phase_text = "Your turn: SELECT and MOVE a worker"
                else:
                    phase_text = "AI's turn: Moving..."
            
            arcade.draw_text(phase_text, 20, SCREEN_HEIGHT - 40,
                           TEXT_COLOR, font_size=20, bold=True)
            
            # AI thinking indicator
            if self.ai_thinking:
                arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, 60, 400, 50,
                                            (255, 255, 255, 200))
                arcade.draw_text("AI thinking...", SCREEN_WIDTH // 2, 60,
                               TEXT_COLOR, font_size=18, anchor_x="center",
                               anchor_y="center")
            
            # Player indicators
            p1_color = PLAYER_1_COLOR if self.state.current_player == 1 else (150, 150, 150)
            p2_color = PLAYER_2_COLOR if self.state.current_player == 2 else (150, 150, 150)
            
            arcade.draw_circle_filled(700, SCREEN_HEIGHT - 60, 25, p1_color)
            arcade.draw_text("You", 740, SCREEN_HEIGHT - 70, TEXT_COLOR, font_size=18)
            arcade.draw_text("(Blue)", 740, SCREEN_HEIGHT - 90, TEXT_COLOR, font_size=14)
            
            arcade.draw_circle_filled(700, SCREEN_HEIGHT - 150, 25, p2_color)
            arcade.draw_text("AI", 740, SCREEN_HEIGHT - 160, TEXT_COLOR, font_size=18)
            arcade.draw_text("(Gold)", 740, SCREEN_HEIGHT - 180, TEXT_COLOR, font_size=14)
    
    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int):
        """Handle mouse clicks"""
        if self.winner:
            # Check restart button
            if (SCREEN_WIDTH // 2 - 100 < x < SCREEN_WIDTH // 2 + 100 and
                SCREEN_HEIGHT // 2 - 45 < y < SCREEN_HEIGHT // 2 + 5):
                self.__init__(self.mode)
            # Check menu button
            elif (SCREEN_WIDTH // 2 - 100 < x < SCREEN_WIDTH // 2 + 100 and
                  SCREEN_HEIGHT // 2 - 115 < y < SCREEN_HEIGHT // 2 - 65):
                menu_view = MenuView()
                self.window.show_view(menu_view)
            return
        
        if self.animating or self.ai_thinking:
            return
        
        # Only allow human input when it's player 1's turn
        if self.state.current_player == 2:
            return
        
        tile = self.get_tile_from_mouse(x, y)
        if tile is None:
            return
        
        row, col = tile
        
        # Placement phase
        if self.state.game_phase == "placement":
            if self.state.add_worker(self.state.current_player, row, col):
                worker = self.state.workers[-1]
                self.update_worker_position(worker)
                
                # Trigger AI placement if it's their turn
                if self.state.game_phase == "placement" and self.state.current_player == 2:
                    self.trigger_ai_move()
            return
        
        # Game phase - move and build
        if not self.state.move_made:
            # Move phase - select worker or move
            if self.selected_tile is None:
                worker = self.state.get_worker_at(row, col)
                if worker and worker.player_id == self.state.current_player:
                    self.selected_tile = (row, col)
                    self.state.selected_worker = worker
                    self.valid_moves = self.state.get_valid_moves(worker)
                    self.valid_builds = []
            else:
                # Try to move
                if (row, col) in self.valid_moves:
                    worker = self.state.selected_worker
                    won = self.state.apply_move(worker, row, col)
                    self.animate_worker(worker)
                    
                    # Check for win
                    if won or self.state.is_win(self.state.current_player):
                        self.winner = self.state.current_player
                        return
                    
                    self.valid_moves = []
                    self.valid_builds = self.state.get_valid_builds(worker)
                    self.selected_tile = (row, col)
                else:
                    # Deselect or select another worker
                    worker = self.state.get_worker_at(row, col)
                    if worker and worker.player_id == self.state.current_player:
                        self.selected_tile = (row, col)
                        self.state.selected_worker = worker
                        self.valid_moves = self.state.get_valid_moves(worker)
                        self.valid_builds = []
                    else:
                        self.selected_tile = None
                        self.state.selected_worker = None
                        self.valid_moves = []
                        self.valid_builds = []
        else:
            # Build phase - can only build with the moved worker
            if (row, col) in self.valid_builds:
                worker = self.state.moved_worker
                self.state.apply_build(worker, row, col)
                
                # Check if AI can move
                if not self.state.has_valid_moves(2):
                    self.winner = 1
                    return
                
                self.selected_tile = None
                self.valid_builds = []
                
                # Trigger AI move
                if not self.winner:
                    self.trigger_ai_move()

def main():
    """Main function to run the game"""
    window = arcade.Window(SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_TITLE)
    menu = MenuView()
    window.show_view(menu)
    arcade.run()

if __name__ == "__main__":
    main()