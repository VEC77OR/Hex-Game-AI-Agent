from src.AgentBase import AgentBase
from src.Board import Board
from src.Move import Move
from src.Colour import Colour
from src.Tile import Tile
import random
import math
import copy

class Node():
    """Represents a node of the game tree."""
    
    
    def __init__(self, board: Board):
        self.board = board
        self.move = None # Move that led to this state
        self.payoffs = 0
        self.visits = 0
        self.children = []
        self.parent = None

    def apply_move_to_board(self, move, colour):
        """Applies a move to the current board state."""
        self.board.tiles[move[0]][move[1]].colour = colour

    def add_child(self, node):
        """Add a node to the list of child nodes."""
        self.children.append(node)
    
class MCTS_agent(AgentBase):
    
    
    # Value weightings based on distance from the edge of the board
    edge_proximity = {0:8, 1:5, 2:3, 3:2, 4:1, 5:0, 6:1, 7:2, 8:3, 9:5, 10:8}
    
    def __init__(self, colour: Colour):
        super().__init__(colour)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """Main method for deciding the move."""
        if turn == 1 and opp_move is None:
            # Choose a balanced opening move
            return self.balanced_opening_move(board)

        if turn == 2 and opp_move is not None:
            centre = board.size // 2
            
            # If the opponents move is the centre use 'swap' move
            if opp_move.x == centre and opp_move.y == centre:
                return Move(-1, -1)  # Swap
            
            # Swap logic
            if self.should_swap(board, opp_move):
                return Move(-1, -1)  # Swap
            else:
                # If opponent's first move is not in the centre and the centre is free, take the centre
                if (opp_move.x != centre or opp_move.y != centre) and board.tiles[centre][centre].colour is None:
                    return Move(centre, centre)
                
                # Play balanced response
                return self.balanced_opening_move(board)
        
        # Use pattern matching for template-based moves
        template_moves = self.find_matching_templates(board)
        valid_template_moves = [
            move for move in template_moves if self.is_template_move_effective(board, move)
        ]
        if valid_template_moves:
            # If there are valid template moves, use one of them at random
            return random.choice(valid_template_moves)


        # Use MCTS if no valid templated moves
        root_node = Node(board)
        root_node.move = opp_move
        # Generate candidate moves using MCTS
        best_moves = self.MCTS(root_node, 100)
        root_node.children = []
        # Use minimax to determine the best move of those candidate moves
        move = self.min_max(root_node, force_moves=best_moves, search_depth=2)[1]
        return move

    def balanced_opening_move(self, board: Board) -> Move:
        """Choose a balanced first move."""
        # Balanced openings for the first move
        if self.colour == Colour.RED:
            # Openings for red player
            balanced_openings = [
                (2, 0),  # a3
                (6, 0),  # a7
                (1, 1),  # b2
                (2, 2),  # c2
                (1, 10), # k2
                (9, 0),  # a10
            ]
        else:
            # Openings for blue player
            balanced_openings = [
                (0, 2),  # c1
                (0, 6),  # g1
                (1, 1),  # b2
                (2, 2),  # c2
                (10, 1), # b11
                (0, 9),  # j1
            ]
            
        # Shuffle the list of openings to pick one randomly
        random.shuffle(balanced_openings)

        for x, y in balanced_openings:
            # Choose a random valid opening
            if board.tiles[x][y].colour is None:
                return Move(x, y)

        # Fallback: Centre of the board
        centre = board.size // 2
        if board.tiles[centre][centre].colour is None:
            return Move(centre, centre)

        # Random fallback
        return self.valid_random_move(board)

    def should_swap(self, board: Board, opp_move) -> bool:
        """Determine if swap is beneficial based on board evaluation."""
        eval_board = [
            [-151, -38, -63, -62, -82, -116, -116, -80, -70, -81, -49, -83, 41],
            [28, 7, 5, 52, -44, -32, 10, -34, 10, -34, 9, 2, -12, 98, 60],
            [11, 107, 124, 104, 57, 22, 15, 78, 57, 63, 123, 87, 23],
            [43, 71, 136, 97, 69, 98, 76, 66, 50, 145, 170, 115, 30],
            [73,  90, 45, 150, 127, 79, 119, 73, 117, 119, 105, 40],
            [44, 96, 247, 170, 116, 100, 102, 140, 86, 169, 0, 52, 42],
            [32, 42, -27, 75, 207, 119, 144, 119, 207, 75, -27, 42, 32],
            [42, 52, 0, 169, 86, 140, 102, 100, 116, 170, 247, 96, 44],
            [40, 105, 23, 119, 117, 73, 119, 79, 127, 150, 45, 90, 73],
            [30, 115, 170, 145, 50, 66, 76, 98, 69, 97, 136, 71, 43],
            [23, 87, 123, 63, 57, 78, 15, 22, 57, 104, 124, 107, 11],
            [60, 98, 2, 9, -34, 10, -34, 10, -32, -44, 52, 5, 7, 28],
            [41, -83, -49, -81, -70, -80, -116, -116, -82, -62, -63, -38, -151]
        ]
        current_eval = eval_board[opp_move.x][opp_move.y]
        print(f"Board evaluation after opponent's move: {current_eval}")

        # Swap if the opponent's first move creates a significant disadvantage
        if current_eval > 70:  # Adjusted threshold based on testing
            print("Swap chosen due to unfavorable board state.")
            return True
        return False
    
    def is_terminal(self, board: Board) -> bool:
        """Determine if the game has ended."""
        return board.has_ended(self.colour) or board.has_ended(Colour.opposite(self.colour))
    
    def min_max(self, root: Node, alpha: int = float('-inf'), beta: int = float('inf'), is_max: bool = True, search_depth: int = 2, force_moves: list[Move] = []) -> tuple[int, Move]:
        """This function performs a minimax search of the game tree.
        Uses an evaluation function and alpha-beta pruning to perform an efficient DFS of the possible moves
        and returns the move with the highest or lowest value for max and min nodes respectively.

        Args:
            root (Node): Node representing the current state of the game.
            alpha (int): Alpha value for pruning.
            beta (int): Beta value for pruning.
            is_max (bool): True if the current node is maximizing, False if minimizing.
            search_depth (int): Depth of the search tree.
            force_moves (list[Move]): List of moves which force the children of the root node.

        Returns:
            tuple[int, Move]: The best evaluation value and the best subsequent move.
        """
        # Terminal node, return node evaluation and pointer to null
        if search_depth == 0 or self.is_terminal(root.board):
            return self.evaluate(root.board), None
        
        # Determine edges from root node
        if (force_moves):
            # Searching a specific subset of moves
            child_moves = force_moves
        else:
            # Searching all possible moves
            child_moves = self.getAvailableMoves(root.board)
        
        # Determine colour of the tiles being played
        child_colour = self.colour if is_max else Colour.opposite(self.colour)
            
        # Find possible child nodes from potential moves
        for move in child_moves:
            # Create new child node
            child_state = copy.deepcopy(root.board)
            child_node = Node(child_state)
            child_node.parent = root
            child_node.move = move
            # Apply move virtually
            child_node.apply_move_to_board(move, child_colour)
            # Add new child node
            root.add_child(child_node)
            
        best_move = None
        
        if is_max:
            # Maximising node
            best_value = float('-inf')
            for child in root.children:
                # Pass up value from child
                child_value = self.min_max(child, alpha, beta, False, search_depth-1)[0]
                if child_value > best_value:
                    best_value = child_value
                    alpha = child_value
                    best_move = Move(child.move[0], child.move[1])
                # Alpha-beta pruning
                if beta <= alpha:
                    break
            return best_value, best_move
        else:
            # Minimising node
            best_value = float('inf')
            for child in root.children:
                # Pass up value from child
                child_value = self.min_max(child, alpha, beta, True, search_depth-1)[0]
                if child_value < best_value:
                    best_value = child_value
                    beta = child_value
                    best_move = Move(child.move[0], child.move[1])
                # Alpha-beta pruning
                if beta <= alpha:
                    break
            return best_value, best_move

    def evaluate(self, board: Board) -> int:
        """Evaluate the current board state."""
        my_tiles = 0
        opp_tiles = 0
        edge_bonus = 0
        connection_bonus = 0

        for i in range(board.size):
            for j in range(board.size):
                tile = board.tiles[i][j]
                if tile.colour == self.colour:
                    my_tiles += 1
                    # Bonus for being near edges
                    if(self.colour == Colour.BLUE):
                        edge_bonus += self.edge_proximity[j]
                    else:
                        edge_bonus += self.edge_proximity[i]
                    # Bonus for connected tiles
                    for neighbour in self.get_neighbors(board, tile):
                        if neighbour.colour == self.colour:
                            connection_bonus += 1
                    
                elif tile.colour == self.opp_colour():
                    opp_tiles += 1
                    
        # Calculate length of the longest cluster (path) of tiles
        longest_path_bonus = self.longest_path(board) * 3

        # Sum all evaluation heuristics
        return (my_tiles - opp_tiles + edge_bonus + connection_bonus + longest_path_bonus)
    
    def longest_path(self, board: Board) -> int:
        """
        This function determines the largest cluster of connected tiles on a board and returns the length of this cluster.
        For Blue this is the y difference, for Red this is the x difference.

        Args:
            board (Board): Board object representing the state of a hex game.

        Returns:
            int: Length of the longest cluster of tiles for this player.
        """
        largest_cluster = set()
        visited = set()
        for row in board.tiles:
            for tile in row:
                # Store position for the set as it is hashable
                position = (tile.x,tile.y)
                if tile.colour == self.colour and position not in visited:
                    current_cluster = set()
                    # If tile is undiscovered investigate cluster
                    current_cluster.add(position)
                    stack = [tile]
                    while stack:
                        # DFS of connected tiles
                        current_tile = stack.pop()
                        position = (current_tile.x,current_tile.y)
                        if current_tile.colour == self.colour and position not in visited:
                            current_cluster.add(position)
                            visited.add(position)
                            stack.extend(self.get_neighbors(board, current_tile))
                    # Save the largest cluster
                    if len(current_cluster) > len(largest_cluster):
                        largest_cluster = current_cluster
        if self.colour == Colour.BLUE:
            # Y distance of cluster for blue player
            largest_cluster = sorted(largest_cluster, key=lambda tile: tile[1], reverse=True)
            shortest_path = largest_cluster[0][1] - largest_cluster[-1][1]
        else:
            # X distance of cluster for red player
            largest_cluster = sorted(largest_cluster, key=lambda tile: tile[0], reverse=True)
            shortest_path = largest_cluster[0][0] - largest_cluster[-1][0]
        return shortest_path
        
    def get_neighbors(self, board: Board, tile: Tile) -> list[Tile]:
        """
        Returns a list of valid neighbor coordinates (x, y) for the tile.
        Ignores neighbors that are outside the board boundaries.
        
        Args:
            board_size: The size of the board (assuming a square board of size N x N).
        
        Returns:
            list[Tile]: A list of neighbouring tiles.
        """
        neighbors = []

        for dx, dy in zip(tile.I_DISPLACEMENTS, tile.J_DISPLACEMENTS):
            neighbor_x = tile.x + dx
            neighbor_y = tile.y + dy

            # Check if the neighbor is within the bounds of the board
            if 0 <= neighbor_x < board.size and 0 <= neighbor_y < board.size:
                neighbors.append(board.tiles[neighbor_x][neighbor_y])
        
        return neighbors           

    def MCTS(self, node: Node, iterations: int) -> list[Move]:
        """
        Performs Monte Carlo tree search on the hex game tree starting at
        a specified root node.

        Args:
            node (Node): Root node of the search tree
            iterations (int): How many iterations the algorithm will run

        Returns:
            list[Move]: List of strong candidate nodes
        """
        for i in range(iterations):
            # Selection
            selected_node = self.select(node)
            
            # Expansion
            if selected_node.board.has_ended(super().colour) == False:
                expanded_node = self.expand(selected_node)
            else:
                expanded_node = selected_node
                
            # Simulation (Play-out)
            payoff = self.simulate(copy.deepcopy(expanded_node.board))
            
            # Backtrack
            self.backpropagate(expanded_node, payoff)

        # Select the 5 most 'secure' child nodes
        best_children = self.secure_n_children(node, 5)
        
        # Alternative child node choices
        #best_move = self.max_robust_n_children(node, n)
        #best_move = self.max_child(node).move

        return [child.move for child in best_children]

    def select(self, node: Node) -> Node:
        """Selects node with the highest utc value."""
        while not self.is_leaf(node):
            child = self.best_utc_child(node)
            if child is None:
                return node  # Stop at the current node
            node = child
        return node

    def best_utc_child(self, node: Node) -> Node:
        """For a given node returns child with the maximum utc value."""
        unvisited = [child for child in node.children if child.visits == 0]
        
        if unvisited:
            # If there are unvisited children, randomly select one
            return random.choice(unvisited)
        
        uct_values = [self.calc_uct(child) for child in node.children]
        if not uct_values:
            return None
        
        best_index = max(range(len(uct_values)),key=lambda i: uct_values[i])
        
        return node.children[best_index]
    
    def calc_uct(self, node: Node) -> int:
        """Calculates the uct value of a given node."""
        C = math.sqrt(2)
        if node.visits == 0:
            return float('inf')  # or any other large value to ensure it gets explored

        exploit = node.payoffs / node.visits
        explore = C * math.sqrt(2 * math.log(node.parent.visits) / node.visits) if node.parent else 0  # Safe check for parent
        return exploit + explore
    
    def expand(self, node: Node) -> Node:
        """Expands the given node and returns one of its child nodes."""
        moves = self.getAvailableMoves(node.board)
        # Prioritize moves based on heuristics
        moves.sort(key=lambda m: self.evaluate_move_heuristic(node.board, m), reverse=True)
        moves = moves[:10]  # Limit to top 10 moves
        
        for move in moves:
            next_board = copy.deepcopy(node.board)
            next_board.tiles[move[0]][move[1]].colour = super().colour
            child_node = Node(next_board)
            child_node.parent = node
            child_node.move = move
            node.add_child(child_node)

        return random.choice(node.children)

    def evaluate_move_heuristic(self, board: Board, move: tuple) -> int:
        """Assigns heuristic value based on how close a move is to the centre of the board."""
        centre = board.size // 2
        return - (abs(move[0] - centre) + abs(move[1] - centre))

    def simulate(self, board: Board) -> int:
        """Performs random moves to simulate a playout from a board state to the end of the game and returns the result."""
        current_colour = self.colour
        while not board.has_ended(Colour.RED) and not board.has_ended(Colour.BLUE):  # Simulate until the game ends
            move = self.valid_random_move(board)
            if move == 'No Moves Available':
                break
            board.tiles[move.x][move.y].colour = current_colour
            current_colour = Colour.opposite(current_colour)
            
        # Return payoff depending on who won
        winner = board.get_winner()
        return 1 if winner == self.colour else -1
    
    def backpropagate(self, node: Node, payoff: int):
        """Backpropagates the payoff from leaf node to the root of the game tree."""
        while node is not None:
            node.visits += 1
            node.payoffs += payoff
            node = node.parent
    
    def secure_n_children(self, node: Node, n: int) -> Node:
        """Returns n children with teh maximum lower confidence bound."""
        if not node.children:
            return None  # No children to evaluate

        C = 0.5  # Confidence level, can be adjusted
        parent_visits = node.visits

        # Compute the lower confidence bound for each child
        scores = []
        for child in node.children:
            if child.visits > 0:  # Avoid division by zero
                avg_payoff = child.payoffs / child.visits
                confidence_term = C * math.sqrt((2 * math.log(parent_visits)) / child.visits)
                lower_bound = avg_payoff - confidence_term
                scores.append((lower_bound, child))
            else:
                scores.append((float('-inf'), child))  # Penalize unvisited nodes

        # Select the children with the maximum lower confidence bound
        scores = sorted(scores, key=lambda x: x[0], reverse=True)
        return [child for _, child in scores[:n]]

    def max_robust_n_children(self, node: Node, n: int) -> list[Node]:
        """Returns n children with the maximum robustness score."""
        if not node.children:
            return None  # No children to evaluate
        # Compute a robustness score for each child
        scores = []
        for child in node.children:
            if child.visits > 0:  # Avoid division by zero
                avg_payoff = child.payoffs / child.visits
                robustness_score = avg_payoff * child.visits  # Combine quality and visits
                scores.append((robustness_score, child))
            else:
                scores.append((float('-inf'), child))  # Penalize unvisited nodes

        # Select the child with the highest robustness score
        scores = sorted(scores, key=lambda x: x[0], reverse=True)
        return [child for _, child in scores[:n]]
    
    def max_child(self, node: Node) -> Node:
        """Returns the child with the greatest (visits/payoff) value."""
        if not node.children:
            return None  # or handle the case appropriately
        
        visit_counts = [child.visits for child in node.children]
        payoffs = [child.payoffs for child in node.children]
        best_index = max(range(len(visit_counts)),key=lambda i: visit_counts[i]/payoffs[i])
        return node.children[best_index]

    def is_leaf(self, node: Node):
        """Determines if a given node is a leaf node."""
        return not node.children and not node.board.has_ended(super().colour) and not node.board.has_ended(Colour.opposite(super().colour))

    def getAvailableMoves(self, board: Board) -> list:
        """
        Returns a list of tuples containing (x,y) positions of the available moves.
        Does not return instances of Move class. Only returns coordinates.
        """
        tiles = []
        for i in range(board.size):
            for j in range(board.size):
                if board.tiles[i][j].colour == None:
                    tiles.append((i, j))
        
        return tiles
    
    def valid_random_move(self, board) -> Move:
        """Generates a random valid move on the board."""
        available_moves = self.getAvailableMoves(board)
        if available_moves:
            random_x, random_y = available_moves[random.randint(0, len(available_moves)-1)]
            return Move(random_x, random_y)
        return 'No Moves Available'  

    def load_templates(self) -> list[dict]:
        """Load predefined templates from Hex Strategy Guide."""
        return [
            {
                "name": "Edge Connection",
                "pattern": [
                    [1, 0],
                    [0, 0]
                ],
                "priority": 8
            },
            {
                "name": "Edge Connection",
                "pattern": [
                    [0, 1],
                    [0, 0]
                ],
                "priority": 8
            },
            {
                "name": "Edge Connection",
                "pattern": [
                    [0, 0],
                    [1, 0]
                ],
                "priority": 8
            },
            {
                "name": "Edge Connection",
                "pattern": [
                    [0, 0],
                    [0, 1]
                ],
                "priority": 8
            },
            {
                "name": "Bridge",
                "pattern": [
                    [1, 0],
                    [0, 1]
                ],
                "priority": 10
            },
            {
                "name": "Bridge",
                "pattern": [
                    [0, 1],
                    [1, 0]
                ],
                "priority": 10
            },
            {
                "name": "Ladder",
                "pattern": [
                    [1, 0, 1],
                    [0, 1, 0]
                ],
                "priority": 8
            },
            {
                "name": "Ladder",
                "pattern": [
                    [1, 0],
                    [0, 1],
                    [1, 0]
                ],
                "priority": 8
            },
            {
                "name": "Fork",
                "pattern": [
                    [0, 1, 0],
                    [1, 0, 1]
                ],
                "priority": 9
            },
            {
                "name": "Fork",
                "pattern": [
                    [0, 1],
                    [1, 0],
                    [0, 1]
                ],
                "priority": 9
            }
        ]

    def match_template(self, board: Board, pattern: list, x: int, y: int) -> bool:
        """
        Matches a template at position (x, y) on the board.
        
        Args:
            board (Board): The current board.
            pattern (list): A 2D list representing the template pattern.
            x (int): Row index to start matching.
            y (int): Column index to start matching.

        Returns:
            bool: True if the template matches, otherwise False.
        """
        for i, row in enumerate(pattern):
            for j, value in enumerate(row):
                # Ensure within board boundaries
                if x + i >= board.size or y + j >= board.size:
                    return False

                tile = board.tiles[x + i][y + j]
                if value == 1 and tile.colour != self.colour:
                    return False
                if value == -1 and tile.colour == self.opp_colour():
                    return False
                if value == 0 and tile.colour is not None:
                    return False
        return True

    def find_matching_templates(self, board: Board) -> list[Move]:
        """
        Finds all moves that match any template on the board.

        Args:
            board (Board): The current game board.

        Returns:
            list[Move]: List of valid moves that match templates.
        """
        templates = self.load_templates()
        matching_moves = []

        for template in templates:
            for x in range(board.size):
                for y in range(board.size):
                    if self.match_template(board, template["pattern"], x, y):
                        # Ensure the central position of the template is a valid move
                        central_x = x + len(template["pattern"]) // 2
                        central_y = y + len(template["pattern"][0]) // 2
                        if (0 <= central_x < board.size and 
                            0 <= central_y < board.size and 
                            board.tiles[central_x][central_y].colour is None):
                            matching_moves.append(Move(central_x, central_y))
                            
        return matching_moves

    def is_template_move_effective(self, board: Board, move: Move) -> bool:
        """
        Evaluate if the move derived from a template improves the position.

        Args:
            board (Board): The current game board.
            move (Move): The move to evaluate.

        Returns:
            bool: True if the move improves the position, False otherwise.
        """
        # Check if the move connects two regions of our color
        connected_before = self.connected_regions(board, self.colour)
        board.tiles[move.x][move.y].colour = self.colour
        connected_after = self.connected_regions(board, self.colour)
        board.tiles[move.x][move.y].colour = None  # Undo the move

        return len(connected_after) > len(connected_before)

    def connected_regions(self, board: Board, colour: Colour) -> list:
        """
        Calculate connected regions of a given color on the board.

        Args:
            board (Board): The game board.
            colour (Colour): The color to evaluate.

        Returns:
            list: A list of connected regions (as sets of positions).
        """
        visited = set()
        regions = []

        def dfs(x, y):
            stack = [(x, y)]
            region = set()

            while stack:
                cx, cy = stack.pop()
                if (cx, cy) in visited:
                    continue
                visited.add((cx, cy))
                region.add((cx, cy))

                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = cx + dx, cy + dy
                    if (0 <= nx < board.size and
                        0 <= ny < board.size and
                        board.tiles[nx][ny].colour == colour and
                        (nx, ny) not in visited):
                        stack.append((nx, ny))
            return region

        for i in range(board.size):
            for j in range(board.size):
                if board.tiles[i][j].colour == colour and (i, j) not in visited:
                    regions.append(dfs(i, j))

        return regions
