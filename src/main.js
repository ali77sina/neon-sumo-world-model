/**
 * NEON SUMO - AI Training Data Factory
 * 
 * Fixed 256x256 resolution for ML training.
 * Saves frames + RED player inputs only (Blue is "living furniture" predicted by AI).
 * 
 * URL Params:
 *   ?seed=123       - Seed for reproducible random behavior
 *   ?session_id=abc - Unique session ID for data collection
 *   ?server=true    - Enable server-based data collection
 */

import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import RAPIER from '@dimforge/rapier3d-compat';

// ============================================================================
// URL PARAMS & SESSION CONFIG
// ============================================================================

const urlParams = new URLSearchParams(window.location.search);
const SESSION_ID = urlParams.get('session_id') || `session_${Date.now()}`;
const SEED = parseInt(urlParams.get('seed')) || Math.floor(Math.random() * 1000000);
const SERVER_MODE = urlParams.get('server') === 'true';
const DATA_SERVER_URL = 'http://localhost:8000';

// ============================================================================
// SEEDED RANDOM NUMBER GENERATOR (Linear Congruential Generator)
// ============================================================================

class SeededRandom {
  constructor(seed) {
    this.seed = seed;
    this.state = seed;
  }
  
  // Returns a random number between 0 and 1
  next() {
    // LCG parameters (same as glibc)
    this.state = (this.state * 1103515245 + 12345) & 0x7fffffff;
    return this.state / 0x7fffffff;
  }
  
  // Returns a random integer between min and max (inclusive)
  nextInt(min, max) {
    return Math.floor(this.next() * (max - min + 1)) + min;
  }
  
  // Returns a random float between min and max
  nextFloat(min, max) {
    return this.next() * (max - min) + min;
  }
  
  // Pick a random element from an array
  pick(array) {
    return array[Math.floor(this.next() * array.length)];
  }
}

// Global seeded random instance
const rng = new SeededRandom(SEED);

// ============================================================================
// CONFIGURATION
// ============================================================================

export const CONFIG = {
  canvas: { width: 256, height: 256 },
  arena: { radius: 6, height: 0.5, segments: 6 },
  physics: {
    gravity: { x: 0, y: -25, z: 0 },
    friction: 0.5,
    restitution: 0.1,
    linearDamping: 2.0,
    angularDamping: 1.0
  },
  player: {
    mass: 4.0,
    moveForce: 60,        // Reduced for slower movement
    maxSpeed: 2.5,        // Reduced max speed
    capsuleRadius: 0.35,
    capsuleHalfHeight: 0.6,
    modelScale: 0.013,
    modelYOffset: -0.95,
    turnSpeed: 8
  },
  bot: {
    behaviorChangeInterval: 3000,
    behaviors: ['aggressive', 'drunk', 'still'],
    punchCooldown: 1500,
    punchRange: 1.8
  },
  animation: {
    crossfadeDuration: 0.2,
    movingVelocityThreshold: 0.3,  // Lower threshold for slower speeds
    stateChangeDelay: 0.12
  },
  respawn: { fallThreshold: -5, spawnHeight: 1.2 },
  recording: {
    enabled: true,
    maxFrames: 10000,
    autoDownload: true
  }
};

// ============================================================================
// GAME STATE & RECORDING
// ============================================================================

export const GameState = {
  // RED player inputs (the "human" controller we're training)
  redInputs: {
    forward: 0,   // W
    backward: 0,  // S
    left: 0,      // A
    right: 0,     // D
    punch: 0      // Space
  },
  positions: { red: { x: 0, y: 0, z: 0 }, blue: { x: 0, y: 0, z: 0 } },
  animationStates: { red: 'idle', blue: 'idle' },
  frame: 0,
  sessionId: SESSION_ID,
  seed: SEED
};

// Recording buffer for ML training data
const recordingBuffer = {
  frames: [],
  metadata: {
    resolution: [CONFIG.canvas.width, CONFIG.canvas.height],
    startTime: null,
    fps: 60,
    sessionId: SESSION_ID,
    seed: SEED
  }
};

// ============================================================================
// DATA COLLECTION (Multi-pass rendering)
// ============================================================================

let originalMaterials = new Map();
let dataCollectionEnabled = SERVER_MODE;
let frameStep = 0;

// Depth capture using WebGL render target
let depthRenderTarget = null;
let depthPostScene = null;
let depthPostCamera = null;
let depthPostMaterial = null;

function initDepthCapture() {
  // Create render target with depth texture
  depthRenderTarget = new THREE.WebGLRenderTarget(256, 256);
  depthRenderTarget.depthTexture = new THREE.DepthTexture();
  depthRenderTarget.depthTexture.format = THREE.DepthFormat;
  depthRenderTarget.depthTexture.type = THREE.UnsignedShortType;
  
  // Create post-processing scene to visualize depth
  depthPostCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  depthPostScene = new THREE.Scene();
  
  depthPostMaterial = new THREE.ShaderMaterial({
    uniforms: {
      tDepth: { value: null },
      cameraNear: { value: 0.1 },
      cameraFar: { value: 100 }
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform sampler2D tDepth;
      uniform float cameraNear;
      uniform float cameraFar;
      varying vec2 vUv;
      
      float linearizeDepth(float depth) {
        float z = depth * 2.0 - 1.0;
        return (2.0 * cameraNear * cameraFar) / (cameraFar + cameraNear - z * (cameraFar - cameraNear));
      }
      
      void main() {
        float depth = texture2D(tDepth, vUv).r;
        float linearDepth = linearizeDepth(depth);
        
        // Normalize to 0-1 range based on near/far
        float normalized = (linearDepth - cameraNear) / (cameraFar - cameraNear);
        normalized = clamp(normalized, 0.0, 1.0);
        
        // Invert so close = white, far = black
        normalized = 1.0 - normalized;
        
        // Apply contrast boost (power curve)
        normalized = pow(normalized, 0.6);
        
        gl_FragColor = vec4(vec3(normalized), 1.0);
      }
    `
  });
  
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), depthPostMaterial);
  depthPostScene.add(quad);
  
  console.log('📷 Depth capture initialized');
}

// Simple grayscale depth material - works for ALL meshes
let depthMaterial, normalMaterial;

function initDataCollection() {
  console.log(`📊 Data Collection: ${dataCollectionEnabled ? 'ENABLED' : 'DISABLED'}`);
  console.log(`🎲 Seed: ${SEED}`);
  console.log(`📁 Session: ${SESSION_ID}`);
  
  if (dataCollectionEnabled) {
    // Notify server of session start
    fetch(`${DATA_SERVER_URL}/session/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: SESSION_ID,
        seed: SEED,
        timestamp: new Date().toISOString()
      })
    }).catch(err => console.warn('Server not available:', err.message));
  }
}

function storeMaterials() {
  originalMaterials.clear();
  scene.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      // Store original material
      originalMaterials.set(obj.uuid, obj.material);
    }
  });
}

function applyDepthMaterials() {
  const near = camera.near;
  const far = camera.far;
  
  scene.traverse((obj) => {
    if (obj.isMesh && originalMaterials.has(obj.uuid)) {
      // Create a simple depth-based material for each mesh
      // Using MeshBasicMaterial with a gray color based on position won't work
      // Instead, we'll use MeshDepthMaterial which Three.js handles internally
      const depthMat = new THREE.MeshDepthMaterial({
        depthPacking: THREE.BasicDepthPacking
      });
      obj.material = depthMat;
    }
  });
}

function applyNormalMaterials() {
  scene.traverse((obj) => {
    if (obj.isMesh && originalMaterials.has(obj.uuid)) {
      obj.material = new THREE.MeshNormalMaterial({
        flatShading: false
      });
    }
  });
}

function restoreMaterials() {
  scene.traverse((obj) => {
    if (obj.isMesh && originalMaterials.has(obj.uuid)) {
      obj.material = originalMaterials.get(obj.uuid);
    }
  });
}

async function captureAndSendFrame(inputs, step) {
  if (!dataCollectionEnabled) return;
  
  // Initialize depth capture on first use
  if (!depthRenderTarget) {
    initDepthCapture();
  }
  
  // Store materials on first capture
  if (originalMaterials.size === 0) {
    storeMaterials();
  }
  
  // Store background
  const originalBackground = scene.background;
  
  // Pass 1: RGB (normal render)
  renderer.render(scene, camera);
  const rgbData = renderer.domElement.toDataURL('image/png');
  
  // Pass 2: Depth using render target with depth texture
  depthPostMaterial.uniforms.cameraNear.value = camera.near;
  depthPostMaterial.uniforms.cameraFar.value = camera.far;
  
  renderer.setRenderTarget(depthRenderTarget);
  renderer.render(scene, camera);
  depthPostMaterial.uniforms.tDepth.value = depthRenderTarget.depthTexture;
  
  renderer.setRenderTarget(null);
  renderer.render(depthPostScene, depthPostCamera);
  const depthData = renderer.domElement.toDataURL('image/png');
  
  // Pass 3: Normals - apply material to each mesh individually
  scene.traverse((obj) => {
    if (obj.isMesh && originalMaterials.has(obj.uuid)) {
      obj.material = new THREE.MeshNormalMaterial();
    }
  });
  scene.background = new THREE.Color(0x8080ff);
  renderer.render(scene, camera);
  const normalData = renderer.domElement.toDataURL('image/png');
  
  // Restore original materials
  restoreMaterials();
  scene.background = originalBackground;
  
  // Convert inputs to [W, S, A, D, Punch] format - CAPTURED AT THIS EXACT MOMENT
  const inputArray = [
    inputs.forward,
    inputs.backward,
    inputs.left,
    inputs.right,
    inputs.punch
  ];
  
  // Log alignment verification periodically
  if (step % 50 === 0) {
    console.log(`📊 Frame ${step} alignment check: inputs=[${inputArray.join(',')}]`);
  }
  
  // Send to server (non-blocking)
  try {
    await fetch(`${DATA_SERVER_URL}/frame`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: SESSION_ID,
        step: step,  // Use the captured step number
        rgb: rgbData,
        depth: depthData,
        normal: normalData,
        inputs: inputArray
      })
    });
  } catch (err) {
    // Don't block game if server is down
    if (step % 100 === 0) {
      console.warn(`Frame ${step}: Server unavailable`);
    }
  }
}

// Synchronous wrapper that captures frame data immediately, then sends async
function captureAndSendFrameSync(inputs, step) {
  // Increment frameStep here to ensure it's done synchronously
  frameStep++;
  
  // The actual capture and send can be async
  captureAndSendFrame(inputs, step);
}

// ============================================================================
// GLOBALS
// ============================================================================

let scene, camera, renderer;
let world;
let players = {};
let botRed, botBlue;
let lastTime = 0;
let animationClips = {};
let yBotModel = null;
let isRecording = false;

// ============================================================================
// THREE.JS SETUP - Fixed 256x256, No HUD
// ============================================================================

function initThreeJS() {
  const canvas = document.getElementById('game-canvas');
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);
  
  // Fixed aspect ratio camera with VERY TIGHT frustum for maximum depth contrast
  // Camera at (12, 10, 12) = ~19.7 units from origin
  // Arena floor is at y=0, robots stand ~1.5 units tall
  // Closest point of arena to camera: ~13 units
  // Furthest point of arena from camera: ~26 units
  // TIGHT range: 12 to 28 = 16 unit range (robots will be ~10% of range = good contrast)
  camera = new THREE.PerspectiveCamera(50, 1, 12, 28);
  camera.position.set(12, 10, 12);
  camera.lookAt(0, 0, 0);
  
  renderer = new THREE.WebGLRenderer({ 
    canvas, 
    antialias: false,
    preserveDrawingBuffer: true // Needed for frame capture
  });
  renderer.setSize(CONFIG.canvas.width, CONFIG.canvas.height);
  renderer.setPixelRatio(1);
  renderer.shadowMap.enabled = true;
  
  // Lighting
  scene.add(new THREE.AmbientLight(0x555555, 1.2));
  
  const dirLight = new THREE.DirectionalLight(0xffffff, 1.5);
  dirLight.position.set(8, 15, 8);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.width = 512;
  dirLight.shadow.mapSize.height = 512;
  scene.add(dirLight);
  
  // Neon accent lights
  const cyanLight = new THREE.PointLight(0x00ffff, 0.8, 30);
  cyanLight.position.set(-10, 8, -10);
  scene.add(cyanLight);
  
  const magentaLight = new THREE.PointLight(0xff00ff, 0.6, 30);
  magentaLight.position.set(10, 8, 10);
  scene.add(magentaLight);
}

// ============================================================================
// ARENA
// ============================================================================

function createNeonGridTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  
  ctx.fillStyle = '#080808';
  ctx.fillRect(0, 0, size, size);
  
  ctx.strokeStyle = '#00ffff';
  ctx.lineWidth = 1;
  ctx.globalAlpha = 0.4;
  
  const gridSize = 32;
  for (let i = 0; i <= size; i += gridSize) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(size, i);
    ctx.stroke();
  }
  
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(2, 2);
  return texture;
}

function createHexagonArena() {
  const group = new THREE.Group();
  
  const geo = new THREE.CylinderGeometry(
    CONFIG.arena.radius, CONFIG.arena.radius, CONFIG.arena.height, CONFIG.arena.segments
  );
  const mat = new THREE.MeshStandardMaterial({
    map: createNeonGridTexture(),
    color: 0x1a1a1a,
    metalness: 0.6,
    roughness: 0.4,
    emissive: 0x001515,
    emissiveIntensity: 0.3
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.y = -CONFIG.arena.height / 2;
  mesh.receiveShadow = true;
  group.add(mesh);
  
  // Create hexagonal edge that matches the floor exactly
  const hexPoints = [];
  const radius = CONFIG.arena.radius;
  const segments = CONFIG.arena.segments;
  
  // Generate hexagon vertices (same rotation as CylinderGeometry)
  for (let i = 0; i <= segments; i++) {
    // CylinderGeometry starts at angle 0, so we match that
    const angle = (i / segments) * Math.PI * 2;
    hexPoints.push(new THREE.Vector3(
      Math.sin(angle) * radius,
      0.02,  // Slightly above the floor
      Math.cos(angle) * radius
    ));
  }
  
  // Create line geometry from points
  const edgeGeo = new THREE.BufferGeometry().setFromPoints(hexPoints);
  const edgeMat = new THREE.LineBasicMaterial({ 
    color: 0x00ffff, 
    linewidth: 2 
  });
  const edge = new THREE.Line(edgeGeo, edgeMat);
  group.add(edge);
  
  scene.add(group);
}

// ============================================================================
// ASSET LOADING
// ============================================================================

async function loadAssets() {
  const loader = new FBXLoader();
  const load = (path) => new Promise((res, rej) => loader.load(path, res, undefined, rej));
  
  yBotModel = await load('/assets/Y Bot.fbx');
  
  const [idle, run, punch, falling] = await Promise.all([
    load('/assets/Idle.fbx'),
    load('/assets/Running.fbx'),
    load('/assets/Mutant Punch.fbx'),
    load('/assets/Falling Idle.fbx')
  ]);
  
  animationClips = {
    idle: idle.animations[0],
    run: run.animations[0],
    punch: punch.animations[0],
    falling: falling.animations[0]
  };
}

// ============================================================================
// PLAYER CREATION
// ============================================================================

function createPlayerModel(color) {
  const model = SkeletonUtils.clone(yBotModel);
  model.scale.setScalar(CONFIG.player.modelScale);
  
  model.traverse((child) => {
    if (child.isMesh || child.isSkinnedMesh) {
      child.material = new THREE.MeshStandardMaterial({
        color: color,
        emissive: color,
        emissiveIntensity: 0.6,
        metalness: 0.4,
        roughness: 0.5
      });
      child.castShadow = true;
    }
  });
  
  return model;
}

function createAnimationController(model) {
  const mixer = new THREE.AnimationMixer(model);
  
  const actions = {
    idle: mixer.clipAction(animationClips.idle),
    run: mixer.clipAction(animationClips.run),
    punch: mixer.clipAction(animationClips.punch),
    falling: mixer.clipAction(animationClips.falling)
  };
  
  actions.idle.setLoop(THREE.LoopRepeat);
  actions.run.setLoop(THREE.LoopRepeat);
  actions.falling.setLoop(THREE.LoopRepeat);
  actions.punch.setLoop(THREE.LoopOnce);
  actions.punch.clampWhenFinished = true;
  
  // Speed up for visibility
  actions.run.timeScale = 1.4;
  actions.punch.timeScale = 1.6;
  
  actions.idle.play();
  
  return {
    mixer,
    actions,
    currentState: 'idle',
    previousState: 'idle',
    isPunching: false,
    
    transitionTo(newState) {
      if (this.isPunching && newState !== 'falling') return;
      if (this.currentState === newState) return;
      
      const curr = this.actions[this.currentState];
      const next = this.actions[newState];
      
      this.previousState = this.currentState;
      this.currentState = newState;
      
      curr.fadeOut(CONFIG.animation.crossfadeDuration);
      next.reset().fadeIn(CONFIG.animation.crossfadeDuration).play();
    },
    
    triggerPunch() {
      if (this.isPunching) return;
      this.isPunching = true;
      
      const punchAction = this.actions.punch;
      const currAction = this.actions[this.currentState];
      
      this.previousState = this.currentState;
      this.currentState = 'punch';
      
      currAction.fadeOut(0.08);
      punchAction.reset().fadeIn(0.08).play();
      
      const onFinished = (e) => {
        if (e.action === punchAction) {
          this.isPunching = false;
          this.mixer.removeEventListener('finished', onFinished);
          this.currentState = 'punch';
          this.transitionTo(this.previousState === 'punch' ? 'idle' : this.previousState);
        }
      };
      this.mixer.addEventListener('finished', onFinished);
    },
    
    update(dt) {
      this.mixer.update(dt);
    }
  };
}

function createPlayer(id, color, startPos) {
  const model = createPlayerModel(color);
  model.position.set(startPos.x, startPos.y + CONFIG.player.modelYOffset, startPos.z);
  scene.add(model);
  
  const animController = createAnimationController(model);
  
  const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
    .setTranslation(startPos.x, startPos.y, startPos.z)
    .setLinearDamping(CONFIG.physics.linearDamping)
    .setAngularDamping(CONFIG.physics.angularDamping)
    .lockRotations();
  
  const body = world.createRigidBody(bodyDesc);
  
  const colliderDesc = RAPIER.ColliderDesc.capsule(
    CONFIG.player.capsuleHalfHeight,
    CONFIG.player.capsuleRadius
  )
    .setMass(CONFIG.player.mass)
    .setFriction(CONFIG.physics.friction)
    .setRestitution(CONFIG.physics.restitution);
  
  world.createCollider(colliderDesc, body);
  
  players[id] = { 
    model, 
    body, 
    animController, 
    id, 
    color, 
    punchCooldown: 0,
    // Smooth input state
    currentInput: { x: 0, z: 0 },
    targetInput: { x: 0, z: 0 },
    currentRotation: 0,
    animStateTimer: 0,  // Prevents rapid state changes
    lastAnimState: 'idle',
    respawnCooldown: 0,  // Prevents movement right after spawn
    stunTimer: 0         // Prevents movement after being hit
  };
  return players[id];
}

function respawnPlayer(player, spawnPos) {
  // Reset physics completely
  player.body.setTranslation(spawnPos, true);
  player.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
  player.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
  
  // Reset accumulated forces
  player.body.resetForces(true);
  player.body.resetTorques(true);
  
  // Reset input state completely
  player.currentInput = { x: 0, z: 0 };
  player.targetInput = { x: 0, z: 0 };
  
  // Reset animation state
  player.lastAnimState = 'idle';
  player.animStateTimer = 0.5;  // Give time to settle before state changes
  player.animController.isPunching = false;
  player.animController.transitionTo('idle');
  player.punchCooldown = 0;
  
  // Prevent movement for a short time after spawn
  player.respawnCooldown = 0.5;
  player.stunTimer = 0;  // Clear stun on respawn
}

// ============================================================================
// ANIMATION STATE MACHINE (based on actual physics velocity)
// ============================================================================

function updateAnimationState(player, deltaTime) {
  const vel = player.body.linvel();
  const pos = player.body.translation();
  const horizSpeed = Math.sqrt(vel.x * vel.x + vel.z * vel.z);
  
  // Debug output
  if (player.id === 'red') {
    window.debugVelY = vel.y;
    window.debugHorizSpeed = horizSpeed;
    window.debugPosY = pos.y;
  }
  
  player.punchCooldown = Math.max(0, player.punchCooldown - deltaTime * 1000);
  player.animStateTimer = Math.max(0, player.animStateTimer - deltaTime);
  
  let targetState = player.lastAnimState;
  
  // Check if grounded (on platform) - platform top is at y=0, player center should be around y=0.95
  const isGrounded = pos.y > 0.5 && pos.y < 3 && Math.abs(vel.y) < 2;
  const isInVoid = pos.y < -1;
  
  if (isInVoid) {
    targetState = 'falling';
  } else if (player.animController.isPunching) {
    targetState = 'punch';
  } else if (isGrounded) {
    // Only check run/idle when grounded
    if (horizSpeed > CONFIG.animation.movingVelocityThreshold) {
      targetState = 'run';
    } else {
      targetState = 'idle';
    }
  } else {
    // In air but not in void - could be jumping/landing
    if (vel.y < -1) {
      targetState = 'falling';
    }
    // Otherwise keep current state
  }
  
  // Change state with small delay to prevent flickering
  if (targetState !== player.lastAnimState && player.animStateTimer <= 0) {
    player.lastAnimState = targetState;
    player.animStateTimer = CONFIG.animation.stateChangeDelay;
    player.animController.transitionTo(targetState);
  }
  
  GameState.animationStates[player.id] = player.lastAnimState;
  player.animController.update(deltaTime);
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

function lerp(a, b, t) {
  return a + (b - a) * Math.min(t, 1);
}

function lerpAngle(a, b, t) {
  let diff = b - a;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;
  return a + diff * Math.min(t, 1);
}

// ============================================================================
// BOT AI - Smooth, weighted movement
// ============================================================================

class BotController {
  constructor(playerId, opponentId) {
    this.playerId = playerId;
    this.opponentId = opponentId;
    this.behavior = 'aggressive';
    this.behaviorTimer = 0;
    this.targetDir = { x: 0, z: 0 };
    this.outputDir = { x: 0, z: 0 };
    this.dirChangeTimer = 0;
    this.wantsPunch = false;
  }
  
  update(dt) {
    this.behaviorTimer += dt * 1000;
    this.dirChangeTimer += dt * 1000;
    this.wantsPunch = false;
    
    // Change behavior periodically (using seeded random)
    if (this.behaviorTimer >= CONFIG.bot.behaviorChangeInterval) {
      this.behaviorTimer = 0;
      this.behavior = rng.pick(CONFIG.bot.behaviors);
    }
    
    // Calculate target direction based on behavior
    if (this.behavior === 'aggressive') {
      const myPos = players[this.playerId].body.translation();
      const oppPos = players[this.opponentId].body.translation();
      const dx = oppPos.x - myPos.x;
      const dz = oppPos.z - myPos.z;
      const dist = Math.sqrt(dx * dx + dz * dz);
      
      if (dist > 0.8) {
        this.targetDir = { x: dx / dist, z: dz / dist };
      } else {
        this.targetDir = { x: 0, z: 0 };
        // Punch when close
        if (players[this.playerId].punchCooldown <= 0) {
          this.wantsPunch = true;
        }
      }
    } else if (this.behavior === 'drunk') {
      // Change direction every 1.5-2.5 seconds (using seeded random)
      if (this.dirChangeTimer > 1500 + rng.next() * 1000) {
        this.dirChangeTimer = 0;
        const angle = rng.next() * Math.PI * 2;
        this.targetDir = { x: Math.cos(angle), z: Math.sin(angle) };
      }
    } else {
      // Still - stop moving
      this.targetDir = { x: 0, z: 0 };
    }
    
    // Smoothly interpolate output towards target (faster response)
    const smoothing = 4.0 * dt;
    this.outputDir.x = lerp(this.outputDir.x, this.targetDir.x, smoothing);
    this.outputDir.z = lerp(this.outputDir.z, this.targetDir.z, smoothing);
    
    return { input: { x: this.outputDir.x, z: this.outputDir.z }, wantsPunch: this.wantsPunch };
  }
}

// ============================================================================
// INPUT CONVERSION (for ML training format)
// ============================================================================

function convertInputToMLFormat(input, isPunching) {
  // Convert continuous input to discrete WASD + Punch
  return {
    forward: input.z < -0.3 ? 1 : 0,   // W (negative Z is forward in our coord system)
    backward: input.z > 0.3 ? 1 : 0,   // S
    left: input.x < -0.3 ? 1 : 0,      // A
    right: input.x > 0.3 ? 1 : 0,      // D
    punch: isPunching ? 1 : 0          // Space
  };
}

// ============================================================================
// RECORDING SYSTEM - Save RED inputs only
// ============================================================================

function recordFrame(redInput, redPunching) {
  if (!isRecording || recordingBuffer.frames.length >= CONFIG.recording.maxFrames) return;
  
  // Convert RED's input to ML format (discrete keys)
  const inputs = convertInputToMLFormat(redInput, redPunching);
  
  // Update GameState
  GameState.redInputs = inputs;
  
  // Store frame data
  recordingBuffer.frames.push({
    frame: GameState.frame,
    inputs: [
      inputs.forward,
      inputs.backward,
      inputs.left,
      inputs.right,
      inputs.punch
    ]
  });
}

function downloadRecording() {
  const data = {
    metadata: {
      ...recordingBuffer.metadata,
      totalFrames: recordingBuffer.frames.length,
      endTime: Date.now()
    },
    frames: recordingBuffer.frames
  };
  
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `neon_sumo_training_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

// Export for external use
window.downloadRecording = downloadRecording;
window.GameState = GameState;
window.startRecording = () => {
  isRecording = true;
  recordingBuffer.frames = [];
  recordingBuffer.metadata.startTime = Date.now();
  console.log('🔴 Recording started');
};
window.stopRecording = () => {
  isRecording = false;
  console.log(`⏹️ Recording stopped. ${recordingBuffer.frames.length} frames captured.`);
  if (CONFIG.recording.autoDownload) downloadRecording();
};

// ============================================================================
// PHYSICS
// ============================================================================

async function initPhysics() {
  await RAPIER.init();
  world = new RAPIER.World(CONFIG.physics.gravity);
  
  // Arena collider - make it a thick cylinder so players land on it
  // Position it so the TOP surface is at y = 0
  const arenaThickness = 1.0;
  const arenaDesc = RAPIER.RigidBodyDesc.fixed().setTranslation(0, -arenaThickness / 2, 0);
  const arenaBody = world.createRigidBody(arenaDesc);
  
  const arenaCollider = RAPIER.ColliderDesc.cylinder(
    arenaThickness / 2,  // half-height
    CONFIG.arena.radius * 0.866  // radius (inner radius of hexagon)
  ).setFriction(CONFIG.physics.friction).setRestitution(CONFIG.physics.restitution);
  
  world.createCollider(arenaCollider, arenaBody);
}

function applyInput(player, targetInput, dt) {
  // Update respawn cooldown
  if (player.respawnCooldown > 0) {
    player.respawnCooldown -= dt;
    // During cooldown, don't apply any forces and keep velocity at zero
    player.body.setLinvel({ x: 0, y: player.body.linvel().y, z: 0 }, true);
    player.currentInput = { x: 0, z: 0 };
    return;
  }
  
  // Update stun timer (from being hit by punch)
  if (player.stunTimer > 0) {
    player.stunTimer -= dt;
    // Don't apply any input forces while stunned - let knockback play out
    return;
  }
  
  // Smoothly interpolate input direction
  const inputSmoothing = 8.0 * dt;
  player.currentInput.x = lerp(player.currentInput.x, targetInput.x, inputSmoothing);
  player.currentInput.z = lerp(player.currentInput.z, targetInput.z, inputSmoothing);
  
  const input = player.currentInput;
  const inputMag = Math.sqrt(input.x * input.x + input.z * input.z);
  
  // Get current velocity
  const vel = player.body.linvel();
  const currentSpeed = Math.sqrt(vel.x * vel.x + vel.z * vel.z);
  
  if (inputMag > 0.05) {
    // Normalize input
    const nx = input.x / inputMag;
    const nz = input.z / inputMag;
    
    // Apply force - don't multiply by dt, Rapier handles time integration
    if (currentSpeed < CONFIG.player.maxSpeed) {
      const forceMag = CONFIG.player.moveForce * inputMag;
      player.body.addForce({ 
        x: nx * forceMag, 
        y: 0, 
        z: nz * forceMag 
      }, true);
    }
    
    // Smooth rotation towards movement direction
    const targetRotation = Math.atan2(nx, nz);
    player.currentRotation = lerpAngle(player.currentRotation, targetRotation, CONFIG.player.turnSpeed * dt);
    player.model.rotation.y = player.currentRotation;
  }
}

function syncModels() {
  for (const id in players) {
    const p = players[id];
    const pos = p.body.translation();
    p.model.position.set(pos.x, pos.y + CONFIG.player.modelYOffset, pos.z);
    GameState.positions[id] = { x: pos.x, y: pos.y, z: pos.z };
  }
}

function checkCollision() {
  // Don't apply separation if either player is stunned (let knockback play out)
  if (players.red.stunTimer > 0 || players.blue.stunTimer > 0) {
    return;
  }
  
  // Apply separation force to prevent players sticking together
  const rp = players.red.body.translation();
  const bp = players.blue.body.translation();
  const dx = rp.x - bp.x;
  const dz = rp.z - bp.z;
  const dist = Math.sqrt(dx * dx + dz * dz);
  
  if (dist < 1.2 && dist > 0.1) {
    const nx = dx / dist;
    const nz = dz / dist;
    
    // Small separation force to prevent sticking
    const separationForce = 3;
    players.red.body.applyImpulse({ x: nx * separationForce, y: 0, z: nz * separationForce }, true);
    players.blue.body.applyImpulse({ x: -nx * separationForce, y: 0, z: -nz * separationForce }, true);
  }
}

// Apply knockback when a punch lands
function applyPunchKnockback(attacker, victim) {
  const ap = attacker.body.translation();
  const vp = victim.body.translation();
  const dx = vp.x - ap.x;
  const dz = vp.z - ap.z;
  const dist = Math.sqrt(dx * dx + dz * dz);
  
  // Only apply if victim is in punch range
  if (dist < 2.0 && dist > 0.1) {
    const nx = dx / dist;
    const nz = dz / dist;
    
    // Moderate knockback - enough to push back but not launch off arena
    const knockbackForce = 40;
    const upwardForce = 5;
    
    // Stun the victim briefly
    victim.stunTimer = 0.3;
    
    // Apply the knockback impulse (don't reset velocity, just add to it)
    victim.body.applyImpulse({ 
      x: nx * knockbackForce, 
      y: upwardForce, 
      z: nz * knockbackForce 
    }, true);
    
    console.log(`PUNCH HIT! Distance: ${dist.toFixed(2)}`);
    return true;
  }
  return false;
}

// Pending punches that will land after a delay
let pendingPunches = [];

function checkFalls() {
  const rp = players.red.body.translation();
  if (rp.y < CONFIG.respawn.fallThreshold) {
    respawnPlayer(players.red, { x: -2, y: CONFIG.respawn.spawnHeight, z: 0 });
    // Reset bot direction
    botRed.outputDir = { x: 0, z: 0 };
    botRed.targetDir = { x: 0, z: 0 };
  }
  
  const bp = players.blue.body.translation();
  if (bp.y < CONFIG.respawn.fallThreshold) {
    respawnPlayer(players.blue, { x: 2, y: CONFIG.respawn.spawnHeight, z: 0 });
    // Reset bot direction
    botBlue.outputDir = { x: 0, z: 0 };
    botBlue.targetDir = { x: 0, z: 0 };
  }
}

// ============================================================================
// GAME LOOP
// ============================================================================

let collisionTimer = 0;
let frameSkipCounter = 0;
const CAPTURE_EVERY_N_FRAMES = 2; // Capture every 2nd frame to reduce load
const FIXED_DT = 1 / 60; // Fixed timestep for deterministic physics (60 Hz)

function gameLoop(time) {
  requestAnimationFrame(gameLoop);
  
  // Use fixed timestep for deterministic, reproducible physics
  const dt = FIXED_DT;
  lastTime = time;
  
  if (!world || !players.red || !players.blue) return;
  
  // Bot AI updates (returns smoothed input)
  const redResult = botRed.update(dt);
  const blueResult = botBlue.update(dt);
  
  // Apply inputs with smooth acceleration
  applyInput(players.red, redResult.input, dt);
  applyInput(players.blue, blueResult.input, dt);
  
  // Handle punches - queue knockback with delay so it lands mid-animation
  if (redResult.wantsPunch && players.red.punchCooldown <= 0) {
    players.red.animController.triggerPunch();
    players.red.punchCooldown = CONFIG.bot.punchCooldown;
    // Queue the knockback to happen after 0.2 seconds (when punch "lands")
    pendingPunches.push({ attacker: players.red, victim: players.blue, delay: 0.2 });
  }
  if (blueResult.wantsPunch && players.blue.punchCooldown <= 0) {
    players.blue.animController.triggerPunch();
    players.blue.punchCooldown = CONFIG.bot.punchCooldown;
    pendingPunches.push({ attacker: players.blue, victim: players.red, delay: 0.2 });
  }
  
  // Process pending punches
  pendingPunches = pendingPunches.filter(punch => {
    punch.delay -= dt;
    if (punch.delay <= 0) {
      applyPunchKnockback(punch.attacker, punch.victim);
      return false; // Remove from array
    }
    return true; // Keep in array
  });
  
  // Convert bot input to discrete format for recording
  const discreteInputs = convertInputToMLFormat(redResult.input, redResult.wantsPunch);
  
  // Record RED's input for ML training (Blue = "living furniture")
  recordFrame(redResult.input, redResult.wantsPunch);
  
  // Capture data for server (every N frames to reduce load)
  // Note: We don't await this to keep the game running smoothly,
  // but the step number ensures correct ordering on the server
  frameSkipCounter++;
  if (dataCollectionEnabled && frameSkipCounter >= CAPTURE_EVERY_N_FRAMES) {
    frameSkipCounter = 0;
    // Capture the step number NOW before any async operations
    const currentStep = frameStep;
    captureAndSendFrameSync(discreteInputs, currentStep);
  }
  
  // Physics step
  world.step();
  
  // Sync visuals
  syncModels();
  
  // Animations (with hysteresis)
  updateAnimationState(players.red, dt);
  updateAnimationState(players.blue, dt);
  
  // Collision sparks (throttled)
  collisionTimer += dt;
  if (collisionTimer > 0.15) {
    checkCollision();
    collisionTimer = 0;
  }
  
  // Fall respawn
  checkFalls();
  
  GameState.frame++;
  renderer.render(scene, camera);
}

// ============================================================================
// INIT
// ============================================================================

async function init() {
  console.log('🎮 NEON SUMO - AI Training Data Factory');
  console.log('📐 Resolution: 256x256 (fixed)');
  console.log('🤖 Recording RED inputs only (Blue = living furniture)');
  console.log(`🎲 Seed: ${SEED}`);
  console.log(`📁 Session: ${SESSION_ID}`);
  console.log(`🌐 Server Mode: ${SERVER_MODE ? 'ON' : 'OFF'}`);
  
  initThreeJS();
  createHexagonArena();
  await initPhysics();
  await loadAssets();
  
  // Initialize data collection materials
  initDataCollection();
  
  createPlayer('red', 0xff2244, { x: -2, y: 1.2, z: 0 });
  createPlayer('blue', 0x2244ff, { x: 2, y: 1.2, z: 0 });
  
  botRed = new BotController('red', 'blue');
  botBlue = new BotController('blue', 'red');
  
  // Stagger behaviors using seeded random
  botRed.behaviorTimer = rng.next() * 1000;
  botBlue.behaviorTimer = rng.next() * 1500;
  
  // Auto-start recording
  if (CONFIG.recording.enabled) {
    window.startRecording();
  }
  
  console.log('✅ Ready! Controls:');
  console.log('   startRecording() - Start recording');
  console.log('   stopRecording()  - Stop & download JSON');
  console.log('   downloadRecording() - Download current data');
  if (SERVER_MODE) {
    console.log('   Data being sent to server at:', DATA_SERVER_URL);
  }
  
  requestAnimationFrame(gameLoop);
}

// Expose session info globally for debugging
window.getSessionInfo = () => ({
  sessionId: SESSION_ID,
  seed: SEED,
  serverMode: SERVER_MODE,
  frame: GameState.frame,
  frameStep: frameStep
});

// Enable/disable data collection at runtime
window.setDataCollection = (enabled) => {
  dataCollectionEnabled = enabled;
  console.log(`📊 Data Collection: ${enabled ? 'ENABLED' : 'DISABLED'}`);
};

// Debug snapshot functions - opens image in new tab

window.captureDepthSnapshot = () => {
  // Initialize depth capture on first use
  if (!depthRenderTarget) {
    initDepthCapture();
  }
  
  // Update uniforms
  depthPostMaterial.uniforms.cameraNear.value = camera.near;
  depthPostMaterial.uniforms.cameraFar.value = camera.far;
  
  // Render scene to depth target
  renderer.setRenderTarget(depthRenderTarget);
  renderer.render(scene, camera);
  
  // Set depth texture to post material
  depthPostMaterial.uniforms.tDepth.value = depthRenderTarget.depthTexture;
  
  // Render depth visualization to screen
  renderer.setRenderTarget(null);
  renderer.render(depthPostScene, depthPostCamera);
  
  const dataUrl = renderer.domElement.toDataURL('image/png');
  
  // Render normal scene again
  renderer.render(scene, camera);
  
  // Open in new tab
  const win = window.open();
  win.document.write(`<html><head><title>Depth Snapshot</title><style>body{background:#222;display:flex;flex-direction:column;justify-content:center;align-items:center;min-height:100vh;margin:0;color:#fff;font-family:monospace;}img{border:2px solid #0ff;image-rendering:pixelated;}p{margin-top:10px;}</style></head><body><img src="${dataUrl}" width="512" height="512"><p>White=Close, Black=Far</p></body></html>`);
  console.log('📷 Depth snapshot captured');
};

window.captureNormalSnapshot = () => {
  const originalBackground = scene.background;
  const originalMats = new Map();
  
  // Store original materials and apply normal material to each mesh individually
  scene.traverse((obj) => {
    if (obj.isMesh) {
      originalMats.set(obj.uuid, obj.material);
      // MeshNormalMaterial works on skinned meshes when applied directly
      obj.material = new THREE.MeshNormalMaterial();
    }
  });
  
  scene.background = new THREE.Color(0x8080ff);
  renderer.render(scene, camera);
  const dataUrl = renderer.domElement.toDataURL('image/png');
  
  // Restore
  scene.traverse((obj) => {
    if (obj.isMesh && originalMats.has(obj.uuid)) {
      obj.material = originalMats.get(obj.uuid);
    }
  });
  scene.background = originalBackground;
  renderer.render(scene, camera);
  
  // Open in new tab
  const win = window.open();
  win.document.write(`<html><head><title>Normal Snapshot</title><style>body{background:#222;display:flex;justify-content:center;align-items:center;min-height:100vh;margin:0;}img{border:2px solid #0ff;image-rendering:pixelated;}</style></head><body><img src="${dataUrl}" width="512" height="512"></body></html>`);
  console.log('📷 Normal snapshot captured');
};

window.captureRGBSnapshot = () => {
  renderer.render(scene, camera);
  const dataUrl = renderer.domElement.toDataURL('image/png');
  
  // Open in new tab
  const win = window.open();
  win.document.write(`<html><head><title>RGB Snapshot</title><style>body{background:#222;display:flex;justify-content:center;align-items:center;min-height:100vh;margin:0;}img{border:2px solid #0ff;image-rendering:pixelated;}</style></head><body><img src="${dataUrl}" width="512" height="512"></body></html>`);
  console.log('📷 RGB snapshot captured');
};

init().catch(console.error);
