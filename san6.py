

import arcade
import copy
import math
import time
from typing import List, Tuple, Optional

# Constants
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 800
SCREEN_TITLE = "Santorini"
GRID_SIZE = 6

# Navy, Orange, Sage color scheme
NAVY = (17, 34, 78)
ORANGE = (248, 123, 27)
SAGE = (203, 217, 155)
GREY = (238, 238, 238)
WHITE = (255, 255, 255)

# Game colors using the theme
BACKGROUND_COLOR = NAVY
TILE_BASE_COLOR = (30, 50, 100)
TILE_LEVEL_1 = (40, 65, 115)
TILE_LEVEL_2 = (50, 80, 130)
TILE_LEVEL_3 = (60, 95, 145)
TILE_LEVEL_4 = (70, 110, 160)
PLAYER_1_COLOR = SAGE
PLAYER_2_COLOR = ORANGE
SELECTED_COLOR = (255, 200, 100)
VALID_MOVE_COLOR = (150, 255, 150)
TEXT_COLOR = SAGE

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
        self.game_phase = "placement"
        self.workers_placed = 0
        self.selected_worker = None
        self.move_made = False
        self.moved_worker = None
        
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
                
                if new_height == 4:
                    continue
                
                if new_height > current_height + 1:
                    continue
                
                valid_moves.append((new_row, new_col))
        
        return valid_moves
    
    def apply_move(self, worker: Worker, new_row: int, new_col: int) -> bool:
        """Move a worker to a new position"""
        if (new_row, new_col) not in self.get_valid_moves(worker):
            return False
        
        old_height = self.board[worker.row][worker.col]
        new_height = self.board[new_row][new_col]
        
        worker.row = new_row
        worker.col = new_col
        self.move_made = True
        self.moved_worker = worker
        
        if old_height == 2 and new_height == 3:
            return True
        
        return False
    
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
        """Check if a player has won"""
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
        self.name = "Minimax AI"
    
    def evaluate(self, state: GameState) -> float:
        """Evaluate the game state with heuristics"""
        score = 0.0
        
        opponent_id = 2 if self.player_id == 1 else 1
        
        if state.is_win(self.player_id):
            return 10000.0
        if state.is_win(opponent_id):
            return -10000.0
        
        if not state.has_valid_moves(opponent_id):
            return 10000.0
        if not state.has_valid_moves(self.player_id):
            return -10000.0
        
        my_workers = [w for w in state.workers if w.player_id == self.player_id]
        opp_workers = [w for w in state.workers if w.player_id == opponent_id]
        
        for worker in my_workers:
            height = state.board[worker.row][worker.col]
            score += height * 10
        
        for worker in opp_workers:
            height = state.board[worker.row][worker.col]
            score -= height * 10
        
        for worker in my_workers:
            if state.board[worker.row][worker.col] == 2:
                for move in state.get_valid_moves(worker):
                    if state.board[move[0]][move[1]] == 3:
                        score += 50
        
        for worker in opp_workers:
            if state.board[worker.row][worker.col] == 2:
                for move in state.get_valid_moves(worker):
                    if state.board[move[0]][move[1]] == 3:
                        score -= 50
        
        for worker in opp_workers:
            if state.board[worker.row][worker.col] == 2:
                level3_accessible = False
                for move in state.get_valid_moves(worker):
                    if state.board[move[0]][move[1]] == 3:
                        level3_accessible = True
                        break
                if not level3_accessible:
                    score += 30
        
        center = GRID_SIZE / 2.0
        for worker in my_workers:
            dist = abs(worker.row - center) + abs(worker.col - center)
            score += (GRID_SIZE - dist) * 2
        
        for worker in opp_workers:
            dist = abs(worker.row - center) + abs(worker.col - center)
            score -= (GRID_SIZE - dist) * 2
        
        for worker in my_workers:
            score += len(state.get_valid_moves(worker)) * 1
        
        for worker in opp_workers:
            score -= len(state.get_valid_moves(worker)) * 1
        
        return score
    
    def minimax(self, state: GameState, depth: int, alpha: float, beta: float, 
                maximizing: bool) -> Tuple[float, Optional[Tuple]]:
        """Minimax with alpha-beta pruning"""
        if state.is_win(self.player_id):
            return 10000.0 + depth * 100, None
        if state.is_win(1 if self.player_id == 2 else 2):
            return -10000.0 - depth * 100, None
        
        if depth == 0:
            return self.evaluate(state), None
        
        current_player = state.current_player
        if not state.has_valid_moves(current_player):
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
                    move_state = state.clone()
                    move_worker = None
                    for w in move_state.workers:
                        if w.player_id == worker.player_id and w.row == worker.row and w.col == worker.col:
                            move_worker = w
                            break
                    
                    if move_worker is None:
                        continue
                    
                    won = move_state.apply_move(move_worker, move[0], move[1])
                    
                    if won or move_state.is_win(self.player_id):
                        return 10000.0 + depth * 100, (worker, move, None)
                    
                    builds = move_state.get_valid_builds(move_worker)
                    if not builds:
                        continue
                    
                    for build in builds:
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
                    move_state = state.clone()
                    move_worker = None
                    for w in move_state.workers:
                        if w.player_id == worker.player_id and w.row == worker.row and w.col == worker.col:
                            move_worker = w
                            break
                    
                    if move_worker is None:
                        continue
                    
                    won = move_state.apply_move(move_worker, move[0], move[1])
                    
                    if won or move_state.is_win(opponent_id):
                        return -10000.0 - depth * 100, (worker, move, None)
                    
                    builds = move_state.get_valid_builds(move_worker)
                    if not builds:
                        continue
                    
                    for build in builds:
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

class GreedyAI:
    """Greedy AI that prioritizes immediate gains"""
    def __init__(self, player_id: int):
        self.player_id = player_id
        self.name = "Greedy AI"
    
    def evaluate_move(self, state: GameState, worker: Worker, move: Tuple[int, int], build: Tuple[int, int]) -> float:
        """Evaluate a single move-build combination"""
        score = 0.0
        
        new_height = state.board[move[0]][move[1]]
        old_height = state.board[worker.row][worker.col]
        
        score += (new_height - old_height) * 50
        
        if new_height == 3 and old_height == 2:
            score += 1000
        
        if new_height == 2:
            score += 30
        
        opponent_id = 2 if self.player_id == 1 else 1
        for w in state.workers:
            if w.player_id == opponent_id and state.board[w.row][w.col] == 2:
                dist = abs(w.row - build[0]) + abs(w.col - build[1])
                if dist <= 1 and state.board[build[0]][build[1]] == 2:
                    score += 40
        
        center = GRID_SIZE / 2.0
        dist_to_center = abs(move[0] - center) + abs(move[1] - center)
        score += (GRID_SIZE - dist_to_center) * 5
        
        return score
    
    def get_best_move(self, state: GameState) -> Optional[Tuple]:
        """Get the best move using greedy evaluation"""
        my_workers = [w for w in state.workers if w.player_id == self.player_id]
        
        best_score = float('-inf')
        best_action = None
        
        for worker in my_workers:
            moves = state.get_valid_moves(worker)
            if not moves:
                continue
            
            for move in moves:
                if state.board[worker.row][worker.col] == 2 and state.board[move[0]][move[1]] == 3:
                    return (worker, move, (0, 0))
                
                temp_state = state.clone()
                temp_worker = None
                for w in temp_state.workers:
                    if w.player_id == worker.player_id and w.row == worker.row and w.col == worker.col:
                        temp_worker = w
                        break
                
                if temp_worker is None:
                    continue
                
                temp_state.apply_move(temp_worker, move[0], move[1])
                builds = temp_state.get_valid_builds(temp_worker)
                
                for build in builds:
                    score = self.evaluate_move(state, worker, move, build)
                    
                    if score > best_score:
                        best_score = score
                        best_action = (worker, move, build)
        
        return best_action

class MenuView(arcade.View):
    """Main menu view"""
    # In your MenuView class
    def __init__(self):
        super().__init__()
        self.show_rules = False
        self.show_difficulty = False
        self.scroll_y = 0
        self.rules_content_height = 0 # <-- ADD THIS LINE
        self.setup()

    # In your MenuView class

    # In your MenuView class, replace the on_mouse_scroll method

    def on_mouse_scroll(self, x: int, y: int, scroll_x: int, scroll_y: int):
        """Handle mouse wheel scrolling for the rules popup."""
        if self.show_rules:
            # Adjust scroll position based on mouse wheel movement
            self.scroll_y += scroll_y * 20

            # Define the height of the visible area for scrolling
            panel_height = 620
            visible_area_height = panel_height - 120 # Accounts for header and bottom padding

            # Determine the lower scroll limit (a negative number)
            # If the content is smaller than the visible area, we can't scroll down.
            if self.rules_content_height < visible_area_height:
                min_scroll_y = 0
            else:
                # The scroll limit is the difference between content height and visible area
                min_scroll_y = -(self.rules_content_height - visible_area_height)

            # Clamp the scroll value
            # Prevent scrolling up past the beginning
            self.scroll_y = min(0, self.scroll_y)
            # Prevent scrolling down past the end of the content
            self.scroll_y = max(min_scroll_y, self.scroll_y)

    def __init__(self):
        super().__init__()
        self.show_rules = False
        self.show_difficulty = False
        self.scroll_y = 0  # <-- ADD THIS LINE
        self.setup()
    
    def setup(self):
        arcade.set_background_color(NAVY)
    
    def draw_rounded_button(self, center_x, center_y, width, height, fill_color, outline_color, outline_width, corner_radius):
        """Draw a button with rounded corners"""
        arcade.draw_lrtb_rectangle_filled(
            center_x - width // 2 + corner_radius,
            center_x + width // 2 - corner_radius,
            center_y + height // 2,
            center_y - height // 2,
            fill_color
        )
        arcade.draw_lrtb_rectangle_filled(
            center_x - width // 2,
            center_x + width // 2,
            center_y + height // 2 - corner_radius,
            center_y - height // 2 + corner_radius,
            fill_color
        )
        
        arcade.draw_circle_filled(center_x - width // 2 + corner_radius, center_y + height // 2 - corner_radius, corner_radius, fill_color)
        arcade.draw_circle_filled(center_x + width // 2 - corner_radius, center_y + height // 2 - corner_radius, corner_radius, fill_color)
        arcade.draw_circle_filled(center_x - width // 2 + corner_radius, center_y - height // 2 + corner_radius, corner_radius, fill_color)
        arcade.draw_circle_filled(center_x + width // 2 - corner_radius, center_y - height // 2 + corner_radius, corner_radius, fill_color)
        
        arcade.draw_line(center_x - width // 2 + corner_radius, center_y + height // 2,
                        center_x + width // 2 - corner_radius, center_y + height // 2,
                        outline_color, outline_width)
        arcade.draw_line(center_x - width // 2 + corner_radius, center_y - height // 2,
                        center_x + width // 2 - corner_radius, center_y - height // 2,
                        outline_color, outline_width)
        arcade.draw_line(center_x - width // 2, center_y + height // 2 - corner_radius,
                        center_x - width // 2, center_y - height // 2 + corner_radius,
                        outline_color, outline_width)
        arcade.draw_line(center_x + width // 2, center_y + height // 2 - corner_radius,
                        center_x + width // 2, center_y - height // 2 + corner_radius,
                        outline_color, outline_width)
        
        arcade.draw_arc_outline(center_x - width // 2 + corner_radius, center_y + height // 2 - corner_radius,
                               corner_radius * 2, corner_radius * 2, outline_color, 90, 180, outline_width)
        arcade.draw_arc_outline(center_x + width // 2 - corner_radius, center_y + height // 2 - corner_radius,
                               corner_radius * 2, corner_radius * 2, outline_color, 0, 90, outline_width)
        arcade.draw_arc_outline(center_x - width // 2 + corner_radius, center_y - height // 2 + corner_radius,
                               corner_radius * 2, corner_radius * 2, outline_color, 180, 270, outline_width)
        arcade.draw_arc_outline(center_x + width // 2 - corner_radius, center_y - height // 2 + corner_radius,
                               corner_radius * 2, corner_radius * 2, outline_color, 270, 360, outline_width)
    
    # In your MenuView class

# In your MenuView class

    # In your MenuView class, replace the entire on_draw method

    def on_draw(self):
        """Draw the main menu."""
        self.clear()
        
        # Always reset to the full window at the start of any draw call.
        self.window.use()

        # --- Main Menu Drawing (No Changes Here) ---
        arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT * 0.75, SCREEN_WIDTH, SCREEN_HEIGHT // 2, NAVY)
        arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT * 0.25, SCREEN_WIDTH, SCREEN_HEIGHT // 2, ORANGE)
        arcade.draw_text("Santorini", SCREEN_WIDTH // 2, SCREEN_HEIGHT - 120, SAGE, font_size=72, anchor_x="center", bold=True, font_name=("Helvetica", "Arial", "sans-serif"))
        arcade.draw_text("Build, block, and ascend — victory is just one level away.", SCREEN_WIDTH // 2, SCREEN_HEIGHT - 180, SAGE, font_size=16, anchor_x="center", font_name=("Helvetica", "Arial", "sans-serif"), width=700, align="center")
        self.draw_rounded_button(SCREEN_WIDTH // 2, 370, 300, 55, SAGE, WHITE, 3, 15)
        arcade.draw_text("Player vs AI", SCREEN_WIDTH // 2, 370, WHITE, font_size=26, anchor_x="center", anchor_y="center", bold=True, font_name=("Helvetica", "Arial", "sans-serif"))
        self.draw_rounded_button(SCREEN_WIDTH // 2, 290, 340, 55, SAGE, WHITE, 3, 15)
        arcade.draw_text("Player vs Player", SCREEN_WIDTH // 2, 290, WHITE, font_size=26, anchor_x="center", anchor_y="center", bold=True, font_name=("Helvetica", "Arial", "sans-serif"))
        self.draw_rounded_button(SCREEN_WIDTH // 2, 210, 280, 55, SAGE, WHITE, 3, 15)
        arcade.draw_text("AI vs AI", SCREEN_WIDTH // 2, 210, WHITE, font_size=26, anchor_x="center", anchor_y="center", bold=True, font_name=("Helvetica", "Arial", "sans-serif"))
        self.draw_rounded_button(SCREEN_WIDTH // 2, 130, 240, 50, NAVY, SAGE, 3, 15)
        arcade.draw_text("How to Play", SCREEN_WIDTH // 2, 130, SAGE, font_size=22, anchor_x="center", anchor_y="center", bold=True, font_name=("Helvetica", "Arial", "sans-serif"))
        arcade.draw_text("A strategic board game • 2 players", SCREEN_WIDTH // 2, 50, WHITE, font_size=14, anchor_x="center", font_name=("Helvetica", "Arial", "sans-serif"))

        # --- Difficulty Popup (No Changes Here) ---
        if self.show_difficulty:
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2, SCREEN_WIDTH, SCREEN_HEIGHT, (0, 0, 0, 180))
            panel_width = 500
            panel_height = 300
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2, panel_width, panel_height, WHITE)
            arcade.draw_rectangle_outline(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2, panel_width, panel_height, ORANGE, 5)
            close_x = SCREEN_WIDTH // 2 + panel_width // 2 - 40
            close_y = SCREEN_HEIGHT // 2 + panel_height // 2 - 40
            arcade.draw_circle_filled(close_x, close_y, 25, ORANGE)
            arcade.draw_text("✕", close_x, close_y, WHITE, font_size=30, anchor_x="center", anchor_y="center", bold=True)
            arcade.draw_text("SELECT DIFFICULTY", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 100, NAVY, font_size=32, anchor_x="center", bold=True)
            self.draw_rounded_button(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 20, 320, 60, SAGE, WHITE, 3, 15)
            arcade.draw_text("Easy (Greedy AI)", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 20, WHITE, font_size=24, anchor_x="center", anchor_y="center", bold=True)
            self.draw_rounded_button(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 70, 320, 60, ORANGE, WHITE, 3, 15)
            arcade.draw_text("Hard (Minimax AI)", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 70, WHITE, font_size=24, anchor_x="center", anchor_y="center", bold=True)
            
        # --- Rewritten Rules Popup ---
        if self.show_rules:
            # Step 1: Draw all non-scrolling elements first, using the full window coordinates.
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2, SCREEN_WIDTH, SCREEN_HEIGHT, (0, 0, 0, 180))
            panel_width = 700
            panel_height = 620
            panel_center_y = SCREEN_HEIGHT // 2
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, panel_center_y, panel_width, panel_height, WHITE)
            arcade.draw_rectangle_outline(SCREEN_WIDTH // 2, panel_center_y, panel_width, panel_height, ORANGE, 5)
            close_x = SCREEN_WIDTH // 2 + panel_width // 2 - 40
            close_y = panel_center_y + panel_height // 2 - 40
            arcade.draw_circle_filled(close_x, close_y, 25, ORANGE)
            arcade.draw_text("✕", close_x, close_y, WHITE, font_size=30, anchor_x="center", anchor_y="center", bold=True)
            arcade.draw_text("HOW TO PLAY", SCREEN_WIDTH // 2, panel_center_y + panel_height / 2 - 50, NAVY, font_size=36, anchor_x="center", bold=True, font_name=("Helvetica", "Arial", "sans-serif"))
            
            # Step 2: Define the geometry for the scrollable content area.
            content_margin_x = 40
            content_top_margin = 100
            content_bottom_margin = 20
            
            content_left = (SCREEN_WIDTH / 2) - (panel_width / 2) + content_margin_x
            content_width = panel_width - (2 * content_margin_x)
            
            visible_area_top = panel_center_y + (panel_height / 2) - content_top_margin
            visible_area_bottom = panel_center_y - (panel_height / 2) + content_bottom_margin
            
            # Step 3: Set the viewport ONLY for the scrollable text. This is the key to fixing the zoom bug.
            arcade.set_viewport(0, SCREEN_WIDTH, visible_area_bottom, visible_area_top)

            rules = [
                ("OBJECTIVE", "Be the first player to move one of your workers onto a level 3 tower. This is the primary win condition."),
                ("SETUP", "Each player takes turns placing their two workers anywhere on the empty 6x6 board. Workers cannot be placed on occupied spaces."),
                ("YOUR TURN", "On your turn, you must complete two actions in order: first MOVE, then BUILD. You must always perform both actions if possible."),
                ("MOVEMENT", "Move one worker to an adjacent square (8 directions). You can move up at most one level higher (e.g., Level 0 to 1, or 1 to 2). You can move down any number of levels (e.g., Level 3 to 0). You cannot move onto a space with a dome or another worker."),
                ("BUILDING", "Build one level on an empty square adjacent to the worker you just moved. You can build on any level (0, 1, 2) to increase it. Building on Level 3 creates a dome, which caps that tower and prevents further building or movement to that space."),
                ("WINNING", "You win if one of your workers moves from a level 2 tower up to a level 3 tower. You also win if your opponent has no legal moves (move or build) at the start of their turn for any of their workers."),
            ]
            
            # Step 4: Draw the text and dynamically calculate its total height.
            y_pos = visible_area_top + self.scroll_y
            start_y = y_pos
            padding_between_rules = 30
            
            for title, text in rules:
                title_obj = arcade.Text(title, start_x=content_left, start_y=y_pos, color=ORANGE, font_size=16, bold=True, width=content_width, font_name=("Helvetica", "Arial", "sans-serif"))
                title_obj.draw()
                y_pos -= title_obj.content_height + 8
                
                rule_obj = arcade.Text(text, start_x=content_left, start_y=y_pos, color=NAVY, font_size=13, width=content_width, multiline=True, font_name=("Helvetica", "Arial", "sans-serif"))
                rule_obj.draw()
                y_pos -= rule_obj.content_height + padding_between_rules
            
            # Store the calculated height for the scroll function to use.
            self.rules_content_height = start_y - y_pos

            # Step 5: IMMEDIATELY reset the viewport to the full window.
            self.window.use()    
    def on_mouse_press(self, x, y, button, modifiers):
        if self.show_difficulty:
            close_x = SCREEN_WIDTH // 2 + 250 - 40
            close_y = SCREEN_HEIGHT // 2 + 150 - 40
            dist = math.sqrt((x - close_x)**2 + (y - close_y)**2)
            if dist < 25:
                self.show_difficulty = False
                return
            
            # Easy button
            if (SCREEN_WIDTH // 2 - 160 < x < SCREEN_WIDTH // 2 + 160 and
                SCREEN_HEIGHT // 2 - 10 < y < SCREEN_HEIGHT // 2 + 50):
                game_view = GameView("human_vs_ai", difficulty="easy")
                self.window.show_view(game_view)
                return
            
            # Hard button
            if (SCREEN_WIDTH // 2 - 160 < x < SCREEN_WIDTH // 2 + 160 and
                SCREEN_HEIGHT // 2 - 100 < y < SCREEN_HEIGHT // 2 - 40):
                game_view = GameView("human_vs_ai", difficulty="hard")
                self.window.show_view(game_view)
                return
            
            if not (SCREEN_WIDTH // 2 - 250 < x < SCREEN_WIDTH // 2 + 250 and
                    SCREEN_HEIGHT // 2 - 150 < y < SCREEN_HEIGHT // 2 + 150):
                self.show_difficulty = False
            return
        
        if self.show_rules:
            
            close_x = SCREEN_WIDTH // 2 + 350 - 40
            close_y = SCREEN_HEIGHT // 2 + 310 - 40
            dist = math.sqrt((x - close_x)**2 + (y - close_y)**2)
            if dist < 25:
                self.show_rules = False
                return
            
            if not (SCREEN_WIDTH // 2 - 350 < x < SCREEN_WIDTH // 2 + 350 and
                    SCREEN_HEIGHT // 2 - 310 < y < SCREEN_HEIGHT // 2 + 310):
                self.show_rules = False
            return
        
        # Player vs AI button - show difficulty selection
        if (SCREEN_WIDTH // 2 - 150 < x < SCREEN_WIDTH // 2 + 150 and
            370 - 27.5 < y < 370 + 27.5):
            self.show_difficulty = True
        
        # Player vs Player button
        elif (SCREEN_WIDTH // 2 - 170 < x < SCREEN_WIDTH // 2 + 170 and
              290 - 27.5 < y < 290 + 27.5):
            game_view = GameView("human_vs_human")
            self.window.show_view(game_view)
        
        # AI vs AI button
        elif (SCREEN_WIDTH // 2 - 140 < x < SCREEN_WIDTH // 2 + 140 and
              210 - 27.5 < y < 210 + 27.5):
            game_view = GameView("ai_vs_ai")
            self.window.show_view(game_view)
        
        # How to Play button
        elif (SCREEN_WIDTH // 2 - 120 < x < SCREEN_WIDTH // 2 + 120 and
              130 - 25 < y < 130 + 25):
            self.show_rules = True

class GameView(arcade.View):
    TILE_SIZE = 75
    TILE_SPACING = 85
    GRID_PIXELS = GRID_SIZE * TILE_SPACING
    MARGIN_X = (SCREEN_WIDTH - GRID_PIXELS) / 2
    MARGIN_Y = (SCREEN_HEIGHT - GRID_PIXELS) / 2
    """Main game view"""
    def __init__(self, mode: str, difficulty: str = "hard"):
        super().__init__()
        self.mode = mode
        self.difficulty = difficulty
        self.state = GameState()
        self.ai_win_streak = 0
        
        # Set up AI players based on mode
        if mode == "human_vs_ai":
            if difficulty == "easy":
                self.ai_player = GreedyAI(2)
            else:
                self.ai_player = AIPlayer(2, depth=2)
            self.ai_player_1 = None
        elif mode == "ai_vs_ai":
            self.ai_player_1 = AIPlayer(1, depth=2)
            self.ai_player = GreedyAI(2)
        else:
            self.ai_player = None
            self.ai_player_1 = None
        
        self.selected_tile = None
        self.valid_moves = []
        self.valid_builds = []
        self.animating = False
        self.ai_thinking = False
        self.ai_delay = 0
        self.winner = None
        
        arcade.set_background_color(NAVY)
    
    def on_show_view(self):
        """Called when view is shown"""
        arcade.schedule(self.update_animation, 1/60)
    
    def on_hide_view(self):
        """Called when view is hidden"""
        arcade.unschedule(self.update_animation)
    
    # Santorini/GameView.py

    def update_animation(self, delta_time):
        """Update worker animations"""
        if self.winner:
            return

        any_animating = False
        for worker in self.state.workers:
            if worker.animating:
                dx = worker.target_x - worker.x
                dy = worker.target_y - worker.y
                dist = math.sqrt(dx*dx + dy*dy)
                
                # --- CORRECTED LOGIC ---
                speed = 10
                # If the remaining distance is less than our speed, just snap to the target
                # This prevents overshooting and the resulting vibration.
                if dist <= speed:
                    worker.x = worker.target_x
                    worker.y = worker.target_y
                    worker.animating = False
                else:
                    # Otherwise, move at a constant speed towards the target
                    worker.x += (dx / dist) * speed
                    worker.y += (dy / dist) * speed
                    any_animating = True
                # --- END OF CORRECTION ---

        self.animating = any_animating

        # Handle AI thinking delay - CRITICAL: Wait for animations to finish!
        if self.ai_thinking:
            self.ai_delay -= delta_time
            if self.ai_delay <= 0 and not self.animating:  # Only proceed when NOT animating
                self.ai_thinking = False
                self.ai_delay = 0
                if self.state.game_phase == "placement":
                    self.ai_place_worker()
                else:
                    self.execute_ai_move()

        # Auto-trigger AI moves in AI vs AI mode (only when not animating or thinking)
        if self.mode == "ai_vs_ai" and not self.animating and not self.ai_thinking and not self.winner:
            if self.state.game_phase == "placement":
                self.trigger_ai_move()
            elif self.state.game_phase == "move":
                self.trigger_ai_move()
    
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
        if self.mode == "human_vs_ai" and self.state.current_player == 2:
            self.ai_thinking = True
            self.ai_delay = 0.5
        elif self.mode == "ai_vs_ai":
            self.ai_thinking = True
            self.ai_delay = 0.8
    
    def execute_ai_move(self):
        """Execute the AI's move"""
        # Select the appropriate AI
        if self.mode == "ai_vs_ai":
            current_ai = self.ai_player_1 if self.state.current_player == 1 else self.ai_player
        else:
            current_ai = self.ai_player
        
        action = current_ai.get_best_move(self.state)
        
        if action is None:
            # AI has no moves
            self.winner = 2 if self.state.current_player == 1 else 1
            if self.mode == "human_vs_ai" and self.winner == 1:
                self.ai_win_streak = 0
            return
        
        worker, move, build = action
        
        actual_worker = None
        for w in self.state.workers:
            if w.player_id == worker.player_id and w.row == worker.row and w.col == worker.col:
                actual_worker = w
                break
        
        if actual_worker is None:
            self.winner = 2 if self.state.current_player == 1 else 1
            if self.mode == "human_vs_ai" and self.winner == 1:
                self.ai_win_streak = 0
            return
        
        if move is not None:
            won = self.state.apply_move(actual_worker, move[0], move[1])
            self.animate_worker(actual_worker)
            
            if won or self.state.is_win(self.state.current_player):
                self.winner = self.state.current_player
                if self.mode == "human_vs_ai":
                    if self.winner == 2:
                        self.ai_win_streak += 1
                    else:
                        self.ai_win_streak = 0
                return
        
        if build is not None:
            self.state.apply_build(actual_worker, build[0], build[1])
            
            next_player = self.state.current_player
            if not self.state.has_valid_moves(next_player):
                self.winner = 1 if next_player == 2 else 2
                if self.mode == "human_vs_ai":
                    if self.winner == 2:
                        self.ai_win_streak += 1
                    else:
                        self.ai_win_streak = 0
    
    # In your GameView class

    def get_tile_center(self, row: int, col: int) -> Tuple[float, float]:
        """Get the screen coordinates for a tile center"""
        x = self.MARGIN_X + (col * self.TILE_SPACING) + self.TILE_SPACING / 2
        y = self.MARGIN_Y + (row * self.TILE_SPACING) + self.TILE_SPACING / 2
        return x, y

    def get_tile_from_mouse(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Convert mouse coordinates to tile coordinates"""
        if x < self.MARGIN_X or x > SCREEN_WIDTH - self.MARGIN_X or \
           y < self.MARGIN_Y or y > SCREEN_HEIGHT - self.MARGIN_Y:
            return None

        col = int((x - self.MARGIN_X) // self.TILE_SPACING)
        row = int((y - self.MARGIN_Y) // self.TILE_SPACING)

        if 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE:
            return (row, col)
        return None
    
    def update_worker_position(self, worker: Worker):
        """Update worker's visual position - stop animation immediately"""
        x, y = self.get_tile_center(worker.row, worker.col)
        height = self.state.board[worker.row][worker.col]
        y += height * 7
        
        worker.x = x
        worker.y = y
        worker.target_x = x
        worker.target_y = y
        worker.animating = False
    
    def animate_worker(self, worker: Worker):
        """Animate worker movement"""
        x, y = self.get_tile_center(worker.row, worker.col)
        height = self.state.board[worker.row][worker.col]
        y += height * 7
        
        worker.target_x = x
        worker.target_y = y
        worker.animating = True
        self.animating = True
    
    def on_draw(self):
        self.clear()
        
        arcade.draw_text("SANTORINI", SCREEN_WIDTH // 2, SCREEN_HEIGHT - 40,
                        SAGE, font_size=36, anchor_x="center", bold=True)
        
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
        
        arcade.draw_rectangle_filled(x, y, 75, 75, color)
        arcade.draw_rectangle_outline(x, y, 75, 75, SAGE, 2)
        
        if height > 0 and height < 4:
            arcade.draw_text(str(height), x, y, SAGE, font_size=22, 
                           anchor_x="center", anchor_y="center", bold=True)
        elif height == 4:
            arcade.draw_circle_filled(x, y, 23, (100, 130, 170))
            arcade.draw_text("DOME", x, y, WHITE, font_size=9, 
                           anchor_x="center", anchor_y="center", bold=True)
        
        if self.selected_tile == (row, col):
            arcade.draw_rectangle_outline(x, y, 75, 75, SELECTED_COLOR, 5)
        elif (row, col) in self.valid_moves or (row, col) in self.valid_builds:
            arcade.draw_rectangle_outline(x, y, 75, 75, VALID_MOVE_COLOR, 4)
    
    def draw_worker(self, worker: Worker):
        """Draw a worker piece"""
        color = PLAYER_1_COLOR if worker.player_id == 1 else PLAYER_2_COLOR
        
        arcade.draw_circle_filled(worker.x, worker.y - 3, 16, (0, 0, 0, 80))
        arcade.draw_circle_filled(worker.x, worker.y, 16, color)
        arcade.draw_circle_outline(worker.x, worker.y, 16, WHITE, 3)
        
        arcade.draw_text(str(worker.player_id), worker.x, worker.y, 
                        NAVY, font_size=13, anchor_x="center", 
                        anchor_y="center", bold=True)
    
    def draw_ui(self):
        """Draw UI elements"""
        if self.winner:
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2,
                                        550, 400, ORANGE)
            arcade.draw_rectangle_outline(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2,
                                         550, 400, WHITE, 4)
            
            if self.mode == "ai_vs_ai":
                winner_ai = self.ai_player_1.name if self.winner == 1 else self.ai_player.name
                winner_name = f"{winner_ai} Wins!"
            else:
                winner_name = "Sage Player" if self.winner == 1 else "Orange Player"
                if self.mode == "human_vs_ai":
                    winner_name = "You" if self.winner == 1 else "AI"
                winner_name += " Wins!"
            
            arcade.draw_text(winner_name, SCREEN_WIDTH // 2, 
                           SCREEN_HEIGHT // 2 + 120, WHITE, font_size=42,
                           anchor_x="center", bold=True)
            
            victory_text = "Victory achieved!"
            if self.mode == "human_vs_ai":
                if self.winner == 2:
                    victory_text = f"AI Win Streak: {self.ai_win_streak}"
                else:
                    if self.ai_win_streak > 0:
                        victory_text = f"Congratulations! You broke the {self.ai_win_streak}-game streak!"
                    else:
                        victory_text = "Congratulations! You win!"
            
            arcade.draw_text(victory_text, SCREEN_WIDTH // 2, 
                           SCREEN_HEIGHT // 2 + 60, GREY, font_size=18,
                           anchor_x="center", width=500, align="center")
            
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 20,
                                        250, 55, SAGE)
            arcade.draw_rectangle_outline(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 20,
                                         250, 55, WHITE, 3)
            arcade.draw_text("Play Again", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 20,
                           NAVY, font_size=22, anchor_x="center",
                           anchor_y="center", bold=True)
            
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 100,
                                        250, 55, NAVY)
            arcade.draw_rectangle_outline(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 100,
                                         250, 55, SAGE, 3)
            arcade.draw_text("Main Menu", SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 100,
                           SAGE, font_size=22, anchor_x="center",
                           anchor_y="center", bold=True)
        else:
            # Status bar at top
            if self.state.game_phase == "placement":
                if self.mode == "human_vs_ai":
                    if self.state.current_player == 1:
                        phase_text = f"Place your worker #{(self.state.workers_placed // 2) + 1}"
                    else:
                        phase_text = "AI is placing..."
                elif self.mode == "ai_vs_ai":
                    ai_name = self.ai_player_1.name if self.state.current_player == 1 else self.ai_player.name
                    phase_text = f"{ai_name} placing..."
                else:
                    phase_text = f"Player {self.state.current_player}: Place worker #{(self.state.workers_placed // 2) + 1}"
            elif self.state.move_made:
                if self.mode == "human_vs_ai":
                    phase_text = "BUILD adjacent to your moved worker" if self.state.current_player == 1 else "AI is building..."
                elif self.mode == "ai_vs_ai":
                    ai_name = self.ai_player_1.name if self.state.current_player == 1 else self.ai_player.name
                    phase_text = f"{ai_name} building..."
                else:
                    phase_text = f"Player {self.state.current_player}: BUILD"
            else:
                if self.mode == "human_vs_ai":
                    phase_text = "SELECT and MOVE a worker" if self.state.current_player == 1 else "AI is moving..."
                elif self.mode == "ai_vs_ai":
                    ai_name = self.ai_player_1.name if self.state.current_player == 1 else self.ai_player.name
                    phase_text = f"{ai_name} moving..."
                else:
                    phase_text = f"Player {self.state.current_player}: MOVE"
            
            arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, SCREEN_HEIGHT - 90, 700, 50, ORANGE)
            arcade.draw_text(phase_text, SCREEN_WIDTH // 2, SCREEN_HEIGHT - 90,
                           WHITE, font_size=19, anchor_x="center",
                           anchor_y="center", bold=True)
            
            # AI thinking indicator
            if self.ai_thinking:
                arcade.draw_rectangle_filled(SCREEN_WIDTH // 2, 70, 300, 50,
                                            ORANGE)
                arcade.draw_rectangle_outline(SCREEN_WIDTH // 2, 70, 300, 50,
                                             SAGE, 3)
                arcade.draw_text("AI thinking...", SCREEN_WIDTH // 2, 70,
                               WHITE, font_size=18, anchor_x="center",
                               anchor_y="center", bold=True)
            
            # Win streak display in human vs AI mode
            if self.mode == "human_vs_ai" and self.ai_win_streak > 0:
                arcade.draw_text(f"AI Streak: {self.ai_win_streak}", SCREEN_WIDTH // 2, 30,
                               ORANGE, font_size=16, anchor_x="center", bold=True)
            
            # Player indicators on the side
            p1_active = self.state.current_player == 1
            p2_active = self.state.current_player == 2
            
            # Player 1 indicator
            p1_color = SAGE if p1_active else (100, 110, 80)
            arcade.draw_circle_filled(50, SCREEN_HEIGHT - 150, 28, p1_color)
            arcade.draw_circle_outline(50, SCREEN_HEIGHT - 150, 28, WHITE, 3)
            arcade.draw_text("1", 50, SCREEN_HEIGHT - 150, NAVY, 
                           font_size=20, anchor_x="center", anchor_y="center", bold=True)
            
            if self.mode == "human_vs_ai":
                label = "YOU"
            elif self.mode == "ai_vs_ai":
                label = "MIN"
            else:
                label = "P1"
            arcade.draw_text(label, 50, SCREEN_HEIGHT - 195, SAGE if p1_active else GREY,
                           font_size=13, anchor_x="center", bold=True)
            
            # Player 2 indicator
            p2_color = ORANGE if p2_active else (150, 80, 20)
            arcade.draw_circle_filled(50, SCREEN_HEIGHT - 260, 28, p2_color)
            arcade.draw_circle_outline(50, SCREEN_HEIGHT - 260, 28, WHITE, 3)
            arcade.draw_text("2", 50, SCREEN_HEIGHT - 250, NAVY, 
                           font_size=20, anchor_x="center", anchor_y="center", bold=True)
            
            if self.mode == "human_vs_ai":
                label = "AI"
            elif self.mode == "ai_vs_ai":
                label = "GRD"
            else:
                label = "P2"
            arcade.draw_text(label, 50, SCREEN_HEIGHT - 305, ORANGE if p2_active else GREY,
                           font_size=13, anchor_x="center", bold=True)
            
            # Game mode indicator
            if self.mode == "human_vs_ai":
                if self.difficulty == "easy":
                    mode_text = "vs Easy AI"
                else:
                    mode_text = "vs Hard AI"
            elif self.mode == "ai_vs_ai":
                mode_text = "AI Battle"
            else:
                mode_text = "vs Player"
            arcade.draw_text(mode_text, 50, 25, SAGE, font_size=11, anchor_x="center")
            
            # Menu button - moved higher to avoid overlap
            arcade.draw_rectangle_filled(SCREEN_WIDTH - 70, SCREEN_HEIGHT - 150, 100, 40, SAGE)
            arcade.draw_text("MENU", SCREEN_WIDTH - 70, SCREEN_HEIGHT - 150, NAVY,
                           font_size=14, anchor_x="center", anchor_y="center", bold=True)
    
    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int):
        """Handle mouse clicks"""
        # Check menu button - updated position
        if (SCREEN_WIDTH - 120 < x < SCREEN_WIDTH - 20 and
            SCREEN_HEIGHT - 170 < y < SCREEN_HEIGHT - 130):
            menu_view = MenuView()
            self.window.show_view(menu_view)
            return
        
        if self.winner:
            # Check restart button
            if (SCREEN_WIDTH // 2 - 125 < x < SCREEN_WIDTH // 2 + 125 and
                SCREEN_HEIGHT // 2 - 47 < y < SCREEN_HEIGHT // 2 + 7):
                if self.mode == "human_vs_ai":
                    self.__init__(self.mode, self.difficulty)
                else:
                    self.__init__(self.mode)
            # Check menu button
            elif (SCREEN_WIDTH // 2 - 125 < x < SCREEN_WIDTH // 2 + 125 and
                  SCREEN_HEIGHT // 2 - 127 < y < SCREEN_HEIGHT // 2 - 73):
                menu_view = MenuView()
                self.window.show_view(menu_view)
            return
        
        if self.animating or self.ai_thinking:
            return
        
        # No human input in AI vs AI mode
        if self.mode == "ai_vs_ai":
            return
        
        # Only allow human input when it's their turn
        if self.mode == "human_vs_ai" and self.state.current_player == 2:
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
                if self.state.game_phase == "placement" and self.mode == "human_vs_ai" and self.state.current_player == 2:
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
                        if self.mode == "human_vs_ai" and self.winner == 1:
                            # Keep the streak value to show in victory message
                            pass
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
                
                # Check if next player can move
                next_player = self.state.current_player
                if not self.state.has_valid_moves(next_player):
                    self.winner = 1 if next_player == 2 else 2
                    if self.mode == "human_vs_ai":
                        if self.winner == 2:
                            self.ai_win_streak += 1
                        # Don't reset streak on player win - we need it for the message
                    return
                
                self.selected_tile = None
                self.valid_builds = []
                
                # Trigger AI move
                if self.mode == "human_vs_ai" and not self.winner:
                    self.trigger_ai_move()

def main():
    """Main function to run the game"""
    window = arcade.Window(SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_TITLE)
    menu = MenuView()
    window.show_view(menu)
    arcade.run()

if __name__ == "__main__":
    main()