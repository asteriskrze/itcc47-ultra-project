import random

from src.api import GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology

# The four steps we can take from a tile: up, down, left, right.
# Each one is (row change, column change).
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

# Random building can get stuck (for example a path that boxes itself in).
# So for each attempt we are allowed to retry building the shape this many times.
TRIES_PER_ATTEMPT = 200


class TerrainGenerator:
    def __init__(self) -> None:
        # We remember nothing between calls, so a brand-new generator
        # gives the same answer as an old one.
        pass

    
    # === main method ===
    
    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        # Our own dice roller. Same seed = same "random" rolls = same map.
        rng = random.Random(seed)

        # Work out how many floor tiles this shape is able to have.
        smallest, biggest = self._count_limits(specification)
        low = max(specification.min_open_tiles, smallest)
        high = min(specification.max_open_tiles, biggest)
        if low > high:
            raise GenerationFailure("TerrainGenerator", "this shape cannot have that many floor tiles")

        # Try up to max_attempts times.
        for attempt in range(specification.max_attempts):
            count = rng.randint(low, high)      # how many floor tiles this time
            floor = self._build_shape(specification, count, rng)
            if floor is not None:               # None means "that attempt failed"
                return self._to_terrain(specification, floor)

        # Every attempt failed.
        raise GenerationFailure("TerrainGenerator", "no acceptable terrain within the attempt budget")

    # === helpers (choosing the shape) ===
    def _count_limits(self, spec):
        """Smallest and biggest number of floor tiles each shape can have."""
        area = spec.rows * spec.columns
        if spec.topology == TerrainTopology.STRAIGHT_PATH:
            return 2, max(spec.rows, spec.columns)   # a line can't be longer than the board's longest side
        if spec.topology == TerrainTopology.BENT_PATH:
            return 3, area                           # a bend needs at least 3 tiles
        if spec.topology == TerrainTopology.BRANCHING_TREE:
            return 4, area                           # a junction needs at least 4 tiles
        return 1, area                               # GENERAL: anything goes

    def _build_shape(self, spec, count, rng):
        """Call the right builder. Each one returns a set of (row, column) floor tiles, or None."""
        if spec.topology == TerrainTopology.STRAIGHT_PATH:
            return self._make_straight(spec, count, rng)
        if spec.topology == TerrainTopology.BENT_PATH:
            return self._make_bent(spec, count, rng)
        if spec.topology == TerrainTopology.BRANCHING_TREE:
            return self._make_tree(spec, count, rng)
        return self._make_general(spec, count, rng)

    # === The four shape builders ===
    def _make_straight(self, spec, count, rng):
        """One straight line, either left-right or up-down."""
        directions = []
        if count <= spec.columns:
            directions.append("horizontal")
        if count <= spec.rows:
            directions.append("vertical")
        if len(directions) == 0:
            return None                          # the line doesn't fit on the board

        floor = set()
        if rng.choice(directions) == "horizontal":
            row = rng.randint(0, spec.rows - 1)
            start = rng.randint(0, spec.columns - count)   # leftmost tile; the line still fits
            for i in range(count):
                floor.add((row, start + i))
        else:
            column = rng.randint(0, spec.columns - 1)
            start = rng.randint(0, spec.rows - count)      # topmost tile; the line still fits
            for i in range(count):
                floor.add((start + i, column))
        return floor

    def _make_bent(self, spec, count, rng):
        """A winding path (one or several turns): grow it one tile at a time from its end."""
        for _ in range(TRIES_PER_ATTEMPT):
            # Start with a single random tile.
            path = [(rng.randint(0, spec.rows - 1), rng.randint(0, spec.columns - 1))]

            while len(path) < count:
                row, column = path[-1]           # the current end of the path
                options = []
                for dr, dc in DIRECTIONS:
                    new_row = row + dr
                    new_column = column + dc
                    if not self._is_inside(spec, new_row, new_column):
                        continue                 # off the board
                    if (new_row, new_column) in path:
                        continue                 # already floor
                    # The new tile may touch ONLY the end of the path (1 neighbour),
                    # otherwise the path would touch itself and make a loop.
                    if self._count_neighbors(path, new_row, new_column) != 1:
                        continue
                    options.append((new_row, new_column))

                if len(options) == 0:
                    break                        # stuck, give up on this try
                path.append(rng.choice(options))

            # Good if it reached the right length AND it is not a straight line.
            if len(path) == count and not self._is_straight(path):
                return set(path)
        return None

    def _make_tree(self, spec, count, rng):
        """A branching shape with no loops and at least one junction."""
        for _ in range(TRIES_PER_ATTEMPT):
            floor = self._grow(spec, count, rng, True)
            if floor is not None and self._has_junction(floor):
                return floor
        return None

    def _make_general(self, spec, count, rng):
        """Any connected blob."""
        return self._grow(spec, count, rng, False)

    # === Small helpers ===
    def _grow(self, spec, count, rng, one_touch_only):
        """Start with one tile and keep adding a random neighbouring tile until we have 'count' tiles.

        one_touch_only=True : a new tile may touch exactly ONE existing tile (so no loops, a tree).
        one_touch_only=False: a new tile may touch any number (loops and blobs are fine).
        """
        floor = {(rng.randint(0, spec.rows - 1), rng.randint(0, spec.columns - 1))}

        while len(floor) < count:
            # Collect every empty tile that is next to the floor and allowed.
            candidates = []
            for row, column in sorted(floor):    # sorted = same order every run (keeps results repeatable)
                for dr, dc in DIRECTIONS:
                    new_row = row + dr
                    new_column = column + dc
                    if not self._is_inside(spec, new_row, new_column):
                        continue
                    if (new_row, new_column) in floor:
                        continue
                    if (new_row, new_column) in candidates:
                        continue
                    if one_touch_only and self._count_neighbors(floor, new_row, new_column) != 1:
                        continue
                    candidates.append((new_row, new_column))

            if len(candidates) == 0:
                return None                      # nowhere left to grow
            floor.add(rng.choice(candidates))
        return floor

    def _is_inside(self, spec, row, column):
        """True if (row, column) is on the board."""
        return 0 <= row < spec.rows and 0 <= column < spec.columns

    def _count_neighbors(self, floor, row, column):
        """How many of the 4 tiles around (row, column) are floor."""
        total = 0
        for dr, dc in DIRECTIONS:
            if (row + dr, column + dc) in floor:
                total += 1
        return total

    def _has_junction(self, floor):
        """A junction is a floor tile with 3 or more floor neighbours."""
        for row, column in floor:
            if self._count_neighbors(floor, row, column) >= 3:
                return True
        return False

    def _is_straight(self, tiles):
        """True if all tiles are in one row or in one column."""
        rows = set()
        columns = set()
        for row, column in tiles:
            rows.add(row)
            columns.add(column)
        return len(rows) == 1 or len(columns) == 1

    def _to_terrain(self, spec, floor):
        """Turn the set of floor tiles into the text grid the project wants."""
        rows = []
        for r in range(spec.rows):
            text = ""
            for c in range(spec.columns):
                if (r, c) in floor:
                    text += "."
                else:
                    text += "#"
            rows.append(text)
        return Terrain(tuple(rows))