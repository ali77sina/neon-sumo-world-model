# Neon Sumo - AI Training Data Factory

A browser-based 3D physics game designed as a "Data Factory" for training Artificial Intelligence. The game plays itself automatically using bots, with a fixed camera perspective optimized for machine learning observation.

## Features

- **Fixed Isometric Camera**: Security-camera style view that never moves - perfect for consistent ML training data
- **256x256 Canvas**: Fixed resolution optimized for AI training pipelines
- **Physics-Based Movement**: Rapier physics with high friction for realistic sumo-style combat
- **Automated Bot Control**: Three behavior modes (Aggressive, Drunk, Still) with readable input states
- **Collision Sparks**: Visual feedback when players collide
- **Auto-Reset Loop**: Players respawn automatically when they fall off

## Quick Start

```bash
# Install dependencies
npm install

# Start development server
npm run dev
```

Open `http://localhost:5173` in your browser.

## Game State API

The `GameState` object is exported and can be read by external systems for training data:

```javascript
import { GameState } from './src/main.js';

// Bot inputs as normalized vectors [-1, 1]
GameState.botInputs.red   // { x: 0.5, z: -0.3 }
GameState.botInputs.blue  // { x: -1, z: 0 }

// Current bot behaviors
GameState.botBehaviors.red   // 'aggressive' | 'drunk' | 'still'
GameState.botBehaviors.blue  // 'aggressive' | 'drunk' | 'still'

// Player positions
GameState.positions.red   // { x: 1.2, y: 0.6, z: -2.1 }
GameState.positions.blue  // { x: -0.5, y: 0.6, z: 1.8 }

// Fall counters
GameState.falls.red   // number
GameState.falls.blue  // number

// Frame counter for training sync
GameState.frame  // number
```

## Bot Behaviors

| Behavior | Description |
|----------|-------------|
| **Aggressive** | Locates opponent and rams directly toward them |
| **Drunk** | Moves in random directions, may fall off edge |
| **Still** | Stands completely motionless |

Bots switch behaviors randomly every 2 seconds.

## Configuration

Edit `CONFIG` in `src/main.js` to adjust:

```javascript
const CONFIG = {
  canvas: { width: 256, height: 256 },
  physics: {
    gravity: { x: 0, y: -30, z: 0 },
    friction: 2.0,
    linearDamping: 3.0
  },
  player: {
    mass: 5.0,
    moveForce: 150,
    maxSpeed: 8
  },
  bot: {
    behaviorChangeInterval: 2000 // ms
  }
};
```

## Visual Design

- **Arena**: Hexagonal platform with cyan neon grid
- **Player 1 (Red)**: Bright red cube
- **Player 2 (Blue)**: Bright blue sphere
- **Background**: Pure black void
- **Sparks**: Yellow particles on collision

## For AI Training Integration

The game is designed to be embedded or controlled externally:

1. **Frame-by-frame data**: Read `GameState.frame` to sync with training loops
2. **Input observation**: `GameState.botInputs` shows exactly what inputs are being applied
3. **State observation**: `GameState.positions` provides world coordinates
4. **Outcome tracking**: `GameState.falls` counts knockouts

## Tech Stack

- **Three.js** - 3D rendering
- **Rapier** - Physics simulation
- **Vite** - Build tool

