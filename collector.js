/**
 * Neon Sumo Data Collector using Puppeteer
 * This script launches multiple headless Chrome instances to collect training data.
 * 
 * Usage: node collector.js [num_instances] [duration_hours]
 * Example: node collector.js 10 24
 */

const puppeteer = require('puppeteer');

const NUM_INSTANCES = parseInt(process.argv[2]) || 10;
const DURATION_HOURS = parseFloat(process.argv[3]) || 24;
const GAME_URL = 'http://localhost:5173';
const SERVER_URL = 'http://localhost:8000';

async function checkServer() {
  try {
    const response = await fetch(`${SERVER_URL}/status`);
    const data = await response.json();
    console.log('✅ Data server is running:', data);
    return true;
  } catch (e) {
    console.error('❌ Data server not running:', e.message);
    return false;
  }
}

async function launchInstance(instanceId, seed, sessionId) {
  console.log(`🚀 [${instanceId}] Starting (seed=${seed}, session=${sessionId})`);
  
  const browser = await puppeteer.launch({
    headless: 'new',
    args: [
      '--no-sandbox',
      '--disable-setuid-sandbox',
      '--disable-dev-shm-usage',
      '--disable-gpu',
      '--use-gl=swiftshader',
      '--use-angle=swiftshader-webgl',
      '--enable-webgl',
      '--window-size=256,256',
      '--disable-extensions',
      '--disable-background-networking'
    ]
  });

  const page = await browser.newPage();
  await page.setViewport({ width: 256, height: 256 });
  
  // Log console messages from the page
  page.on('console', msg => {
    if (msg.type() === 'error') {
      console.log(`❌ [${instanceId}] Console error:`, msg.text());
    }
  });
  
  // Log page errors
  page.on('pageerror', error => {
    console.log(`❌ [${instanceId}] Page error:`, error.message);
  });

  const url = `${GAME_URL}/?server=true&seed=${seed}&session_id=${sessionId}`;
  
  try {
    console.log(`📡 [${instanceId}] Loading ${url}`);
    await page.goto(url, { waitUntil: 'networkidle0', timeout: 60000 });
    console.log(`✅ [${instanceId}] Page loaded successfully`);
    
    // Check if WebGL is working
    const hasWebGL = await page.evaluate(() => {
      try {
        const canvas = document.createElement('canvas');
        return !!(canvas.getContext('webgl') || canvas.getContext('webgl2'));
      } catch (e) {
        return false;
      }
    });
    console.log(`🎮 [${instanceId}] WebGL available: ${hasWebGL}`);
    
    // Keep running for the duration
    const durationMs = DURATION_HOURS * 60 * 60 * 1000;
    console.log(`⏱️  [${instanceId}] Running for ${DURATION_HOURS} hours...`);
    
    // Periodic status check
    const statusInterval = setInterval(async () => {
      try {
        const frameCount = await page.evaluate(() => {
          return window.GameState?.frame || 0;
        });
        console.log(`📊 [${instanceId}] Frame: ${frameCount}`);
      } catch (e) {
        // Page might have crashed
        console.log(`⚠️  [${instanceId}] Status check failed`);
      }
    }, 60000); // Every minute
    
    await new Promise(resolve => setTimeout(resolve, durationMs));
    clearInterval(statusInterval);
    
  } catch (err) {
    console.error(`❌ [${instanceId}] Error:`, err.message);
  } finally {
    await browser.close();
    console.log(`🛑 [${instanceId}] Closed`);
  }
}

async function main() {
  console.log('🎮 Neon Sumo Data Collector');
  console.log('========================================');
  console.log(`📊 Instances: ${NUM_INSTANCES}`);
  console.log(`⏱️  Duration: ${DURATION_HOURS} hours`);
  console.log('========================================\n');

  // Check server first
  const serverOk = await checkServer();
  if (!serverOk) {
    console.log('Please start the data server first: python3 server.py');
    process.exit(1);
  }

  const timestamp = Date.now();
  const instances = [];

  for (let i = 1; i <= NUM_INSTANCES; i++) {
    const seed = timestamp + i * 12345;
    const sessionId = `run_${timestamp}_${i}`;
    
    // Stagger launches to avoid overwhelming the system
    await new Promise(r => setTimeout(r, 3000));
    instances.push(launchInstance(i, seed, sessionId));
  }

  console.log(`\n✅ All ${NUM_INSTANCES} instances launched!`);
  console.log('Monitoring... Press Ctrl+C to stop.\n');

  // Wait for all instances
  await Promise.all(instances);
  console.log('\n✅ All instances completed');
}

main().catch(console.error);
