from src.AgentBase import AgentBase
from src.Board import Board
from src.Move import Move
from src.Colour import Colour
from src.Tile import Tile
from agents.Group1.Node import Node
import random
import heapq
import copy


class Graph():
    def __init__(self, board: Board):
        self.Vertices = set()
        self.Edges = {}

        for i in range(board.size):
            for j in range(board.size):
                tile = board.tiles[i][j]
                if not self.__is_occupied(tile):
                    self.Vertices.add((tile.x,tile.y))
                    neighbors = self.get_neighbors(board.size, tile, board.tiles)
                    # The neighbors of a tile AREEEE the edges of that tile
                    self.Edges.update({(tile.x,tile.y) : neighbors})
                    
        # for key in self.Edges.keys():
        #     print(f"{key} : {self.Edges[key]}")

        #print(self.Vertices)
        #print(len(self.Vertices))
    
    def get_neighbors(self, board_size, tile, tiles):
        """
            Returns a list of valid neighbor coordinates (x, y) for the tile.
            Ignores neighbors that are outside the board boundaries.
            
            :param board_size: The size of the board (assuming a square board of size N x N).
            :return: A list of tuples representing neighbor coordinates.
        """
        neighbors = []

        for dx, dy in zip(tile.I_DISPLACEMENTS, tile.J_DISPLACEMENTS):
            neighbor_x = tile.x + dx
            neighbor_y = tile.y + dy

            # Check if the neighbor is within the bounds of the board
            if 0 <= neighbor_x < board_size and 0 <= neighbor_y < board_size and self.__is_occupied(tiles[neighbor_x][neighbor_y]) == False:
                neighbors.append((neighbor_x, neighbor_y))
        
        return neighbors

    def __is_occupied(self, tile: Tile) -> bool:
        """"
        if the colour is None then return False.
        if the colour is NOT None then return True.

        The is_visited function in the Tile file wasn't returning the correctly so 
        i just made my own :)
        """
        return not tile.colour == None
    

    


class ouragent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """The game engine will call this method to request a move from the agent.
        If the agent is to make the first move, opp_move will be None.
        If the opponent has made a move, opp_move will contain the opponent's move.
        If the opponent has made a swap move, opp_move will contain a Move object with x=-1 and y=-1,
        the game engine will also change your colour to the opponent colour.

        Args:
            turn (int): The current turn
            board (Board): The current board state
            opp_move (Move | None): The opponent's last move

        Returns:
            Move: The agent's move
        """
        
        if turn == 1 and opp_move is None:
            # Balanced opening move
            return self.balanced_opening_move(board)

        if turn == 2 and opp_move is not None:
            # Swap logic
            if self.should_swap(board, opp_move):
                return Move(-1, -1)  # Swap
            else:
                return self.balanced_opening_move(board)

        # Default to minimax for subsequent moves
        _, best_move = self.min_max(board, search_depth=2)
        return best_move if best_move else self.valid_random_move(board)


    def balanced_opening_move(self, board: Board) -> Move:
        """Choose a balanced first move."""
        # Balanced openings for the first move
        balanced_openings = [
            (2, 0),  # a3
            (6, 0),  # a7
            (1, 1),  # b2
            (2, 2),  # c2
            (1, 10), # k2
            (9, 0),  # a10
        ]

        # Shuffle the list of openings to pick one randomly
        random.shuffle(balanced_openings)

        for x, y in balanced_openings:
            if board.tiles[x][y].colour is None:
                return Move(x, y)

        # Fallback: Center of the board
        center = board.size // 2
        if board.tiles[center][center].colour is None:
            return Move(center, center)

        # Random fallback
        return self.valid_random_move(board)


    def should_swap(self, board: Board, opp_move: Move) -> bool:
        """Determine if swap is beneficial."""
        # Evaluate the board after the opponent's first move
        current_eval = self.evaluate(board)

        # Swap if the position strongly favors the opponent
        if current_eval < -10:  # Threshold can be tuned based on testing
            print("Swap chosen due to unfavorable position.")
            return True
        return False

    
    def min_max(self, root: Board, alpha: int = float('-inf'), beta: int = float('inf'), is_max: bool = True, search_depth: int = 5) -> tuple[int, Move]:
        """This function performs a minimax search of the game tree.
        Uses evaluation and alpha-beta pruning to perform an efficient DFS of the possible moves
        and returns the move with the highest or lowest value.

        Args:
            root (Board): Current board state in the game tree.
            alpha (int): Alpha value for pruning.
            beta (int): Beta value for pruning.
            is_max (bool): True if the current node is maximizing, False if minimizing.
            search_depth: Depth of the search tree.

        Returns:
            tuple[int, Move]: The best evaluation value and the best subsequent move.
        """
        # Terminal node, return the evaluated value and pointer to null
        if search_depth == 0:
            return self.evaluate(root), None
        
        best_move = None
        children = []
        
        # Find possible moves from root
        for move in self.__getAvailableMoves(root):
            # Apply move virtually
            child_state = copy.deepcopy(root)
            move_X = move[0]
            move_Y = move[1]
            child_state.set_tile_colour(move_X, move_Y, super().colour)
            # Add board state to children
            children.append(child_state)
        
        if is_max:
            # Maximising node
            best_value = float('-inf')
            for child in children:
                # Pass up value from child
                child_value = self.min_max(child, alpha, beta, False, search_depth-1)[0]
                if child_value > best_value:
                    best_value = child_value
                    alpha = child_value
                    best_move = child
                # Alpha-beta pruning
                if beta <= alpha:
                    break
            return best_value, best_move
        else:
            # Minimising node
            best_value = float('inf')
            for child in children:
                # Pass up value from child
                child_value = self.min_max(child, alpha, beta, True, search_depth-1)[0]
                if child_value < best_value:
                    best_value = child_value
                    beta = child_value
                    best_move = child
                # Alpha-beta pruning
                if beta <= alpha:
                    break
            return best_value, best_move
        
    def evaluate(self, board: Board) -> int:
        """This function evaluates a board state.
        Uses a summation of evaluation methods to return an integer value
        for a given board state.

        Args:
            board (Board): Board state to be evaluated.

        Returns:
            int: Value of evaluated board state.
        """
        dijkstra_evaluation = self.evaluate_dijkstra(board)
        
        return dijkstra_evaluation

    def evaluate_dijkstra(self, board: Board) -> int:
        """Finds the shortest path to a win using Dijkstra's algorithm.
        Uses Dijkstra's algorithm to find the shortest path from one side of the
        board to the other.

        Args:
            board (Board): Board state to be evaluated.

        Returns:
            int: Value of the shortest path.
        """
        #print('We are', super().colour)
        graph = self.__board_to_graph(board)
        # Example source and target (this would depend on your game logic)
        # Assuming we want to move from (0, 0) to (board.size-1, board.size-1)
        start_positions, target_positions = [], []

        if super().colour == Colour.RED:
            # Get top board positions
            for col in range(board.size):
                if board.tiles[0][col].colour != Colour.BLUE:
                    start_positions.append((0, col))
            # Get bottom target positions
            for col in range(board.size):
                if board.tiles[board.size-1][col].colour != Colour.BLUE:
                    target_positions.append((board.size - 1, col))
        elif super().colour == Colour.BLUE:
            # Get left start board positions
            for row in range(board.size):
                if board.tiles[row][0].colour != Colour.RED:
                    start_positions.append((row, 0))
            # Get right target positions
            for row in range(board.size):
                if board.tiles[row][board.size-1].colour != Colour.RED:
                    target_positions.append((row, board.size-1))

        #print('start positions:', start_positions)
        #print('target_positions:', target_positions)
        occupied_tiles = self.__getOccupiedTiles(board)
        #print('Our Occupied tiles:', occupied_tiles)
        paths = []
        
        for start_pos in start_positions:
            for target_pos in target_positions:
                path = self.__dijkstra(graph, start_pos, target_pos)
                # Choose the next move based on the path
                if path and len(path) > 1:
                    paths.append(path)
       
        if paths:
            shortest_path = min(paths, key=len)
            next_move = shortest_path[1]
            return len(shortest_path)
            #return Move(next_move[0], next_move[1])
        
        # Fall back to a random move if no valid path is found
        #return self.valid_random_move(board)
        return -1
    
    
    def valid_random_move(self, board) -> Move:
        #print("Making Random Move..")
        random_i = random.randint(0, board.size - 1)
        random_j = random.randint(0, board.size - 1)
        while (random_i, random_j) in self.__getAllOccupiedTiles(board):
            random_i = random.randint(0, board.size - 1)
            random_j = random.randint(0, board.size - 1)

        return Move(random_i, random_j)

    def __board_to_graph(self, board: Board) -> Graph:
        return Graph(board)

    def __getOccupiedTiles(self, board: Board) -> list:
        tiles = []
        for i in range(board.size):
            for j in range(board.size):
                if board.tiles[i][j].colour == super().colour:
                    tiles.append((i, j))
        return tiles
    
    def __getAllOccupiedTiles(self, board: Board) -> list:
        tiles = []
        for i in range(board.size):
            for j in range(board.size):
                if board.tiles[i][j].colour != None:
                    tiles.append((i, j))
        return tiles
    
    def __getAvailableMoves(self, board: Board) -> list:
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

    def __dijkstra(self, graph: Graph, start: tuple, target: tuple) -> list:
        """
        Implements Dijkstra's algorithm to find the shortest path.
        
        :param graph: The Graph object.
        :param start: Starting vertex as a tuple (x, y).
        :param target: Target vertex as a tuple (x, y).
        :return: List of vertices representing the shortest path, or empty if no path exists.
        """
        # Ensure the target is in the graph
        if target not in graph.Vertices:
            print(f"Target {target} is not in graph.Vertices!")
            return []

        # Initialize distances and priority queue
        distances = {vertex: float('inf') for vertex in graph.Vertices}
        distances[start] = 0
        priority_queue = [(0, start)]  # (distance, vertex)

        # To reconstruct the path
        previous = {vertex: None for vertex in graph.Vertices}

        while priority_queue:
            current_distance, current_vertex = heapq.heappop(priority_queue)

            # Stop if we reached the target
            if current_vertex == target:
                break

            # Skip if a better path has already been found
            if current_distance > distances[current_vertex]:
                continue

            # Explore neighbors
            for neighbor in graph.Edges.get(current_vertex, []):
                distance = current_distance + 1  # All edges have weight 1
                if distance < distances[neighbor]:
                    distances[neighbor] = distance
                    previous[neighbor] = current_vertex
                    heapq.heappush(priority_queue, (distance, neighbor))

        # Reconstruct the path from `start` to `target`
        path = []
        current = target
        while current is not None:
            path.insert(0, current)
            current = previous.get(current)  # Use `.get()` to avoid KeyError

        # Check if the path is valid
        if not path or path[0] != start:
            print(f"No path found from {start} to {target}. Returning empty path.")
            return []

        return path

