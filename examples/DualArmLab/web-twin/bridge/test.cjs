const { chromium } = require('playwright')
const { spawn } = require('node:child_process')
const fs = require('node:fs')
const { tmpdir } = require('node:os')
const { join } = require('node:path')
const { once } = require('node:events')
const assert = require('node:assert/strict')
;(async () => {
  const root = fs.mkdtempSync(join(tmpdir(), 'bridge-test-'))
  const server = spawn('python', ['-B', __dirname + '/fixture_server.py', root], {
    stdio: ['ignore', 'pipe', 'inherit'],
  })
  let browser
  try {
    const url = (await once(server.stdout, 'data'))[0].toString().trim()
    browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] })
    const p = await browser.newPage({ viewport: { width: 1366, height: 768 } })
    const errors = []
    p.on('pageerror', (e) => {
      errors.push(e.message)
      console.error(e.message)
    })
    p.setDefaultTimeout(30000)
    await p.goto(url, { waitUntil: 'domcontentloaded' })
    await p.waitForSelector('#manual.active')
    await p.waitForSelector('#load', { state: 'detached' })
    assert.equal(await p.isVisible('#capturePanel'), false)
    assert.match(await p.innerText('#record'), /开始仿真记录/)
    assert.equal(await p.innerText('#live'), '实机采集')
    await p.click('#history')
    assert.equal(await p.isVisible('#capturePanel'), false)
    await p.click('#live')
    await p.waitForSelector('body.sync')
    const checkLock = async (locked) => {
      for (const id of ['#manual', '#history']) assert.equal(await p.isDisabled(id), locked)
    }
    const token = await p.evaluate(
      () =>
        document.querySelector('script:not([src])') &&
        [...document.scripts]
          .map((s) => s.textContent.match(/const key\s*=\s*['"]([0-9a-f]+)['"]/))
          .find(Boolean)[1],
    )
    const post = (path, run, extra = {}) =>
      p.request.post(new URL(path, url).href, {
        headers: { Origin: new URL(url).origin, 'X-Bridge': token, 'X-Run': String(run), ...extra },
      })
    assert.equal((await post('/start', 0, { Origin: 'https://example.org' })).status(), 403)
    assert.equal((await post('/confirm', 0)).status(), 409)
    const req = await p.request.post(new URL('/start', url).href)
    assert.equal(req.status(), 403)
    await p.waitForFunction(() => document.getElementById('waitTitle').textContent.startsWith('等待'))
    assert.equal(await p.locator('#record').isVisible(), false)
    await p.click('#reviewToggle')
    await p.waitForFunction(() => document.querySelector('#reviewInfo').textContent.includes('暂无可回放'))
    await p.click('#manual')
    await p.waitForSelector('#cameraWindow', { state: 'hidden' })
    await p.click('#live')
    await checkLock(false)
    await p.click('#startRun')
    await checkLock(true)
    await p.waitForSelector('#stopRun')
    assert.equal((await post('/start', 1)).status(), 409)
    assert.equal((await post('/discard', 1)).status(), 409)
    assert.equal((await post('/stop', 0)).status(), 409)
    try {
      await p.waitForSelector('#confirmRun', { timeout: 24000 })
    } catch (e) {
      console.log(await p.locator('#termLog').textContent())
      throw e
    }
    assert.doesNotMatch(await p.innerText('#termLog'), /测试回调/)
    await p.click('#reviewToggle')
    await p.waitForFunction(() => [...document.querySelectorAll('video')].every((v) => v.readyState >= 2))
    assert.equal(await p.isVisible('#discardClip'), false)
    await p.click('#confirmRun')
    await p.waitForFunction(() => document.querySelector('#runState').textContent === '联合采集中')
    await checkLock(true)
    assert.equal((await post('/confirm', 1)).status(), 409)
    // Drop the first stop before delivery. The next request must retry this run.
    let attempts = 0
    await p.route('**/stop', async (route) => {
      assert.equal(route.request().headers()['x-run'], '1')
      if (++attempts === 1) await route.abort()
      else await route.continue()
    })
    await p.click('#stopRun')
    await p.waitForSelector('#startRun')
    assert.ok(attempts >= 2)
    await p.unroute('**/stop')
    await checkLock(false)
    await p.waitForSelector('#keepClip')
    await p.waitForFunction(() =>
      [...document.querySelectorAll('video')].every((v) => v.readyState >= 2 && v.controls),
    )
    await p.click('#playPair')
    await p.waitForFunction(() => [...document.querySelectorAll('video')].every((v) => v.currentTime > 0.2))
    await p.click('#playPair')
    await p.click('#rewindPair')
    const name = await p.inputValue('#clipPicker')
    const dir = root + '/' + name
    const original = fs.readFileSync(dir + '/top.mp4')
    const source = await p.locator('#topVideo').getAttribute('src')
    const part = await p.request.get(new URL(source, url).href, { headers: { Range: 'bytes=10-127' } })
    assert.equal(part.status(), 206)
    assert.deepEqual(await part.body(), original.subarray(10, 128))
    await p.click('#keepClip')
    assert.ok(fs.existsSync(dir + '/wrist.mp4'))
    await p.click('#reviewToggle')
    await p.click('#discardClip')
    await p.click('#cancelDiscard')
    assert.ok(fs.existsSync(dir + '/时间戳.csv'))
    await p.click('#discardClip')
    await p.click('#doDiscard')
    await p.waitForSelector('#restoreClip')
    assert.ok(!fs.existsSync(dir))
    assert.ok(fs.existsSync(root + '/.discarded/' + name + '/时间戳.csv'))
    await p.click('#restoreClip')
    await p.waitForSelector('#keepClip')
    assert.deepEqual(fs.readFileSync(dir + '/top.mp4'), original)
    await p.click('#closeReview')
    const out = await p.locator('#termLog').textContent()
    console.log(out)
    assert.match(out, /测试回调收到 SIGINT/)
    assert.equal(await p.innerText('#runState'), '命令已结束')
    await p.click('#startRun')
    await p.waitForSelector('#confirmRun', { timeout: 24000 })
    // The server accepted confirmation, but the UI hasn't received the response.
    let release
    const gate = new Promise((resolve) => {
      release = resolve
    })
    let accepted
    const confirmed = new Promise((resolve) => {
      accepted = resolve
    })
    await p.route('**/confirm', async (route) => {
      const response = await route.fetch()
      accepted()
      await gate
      await route.fulfill({ response })
    })
    await p.click('#confirmRun')
    await confirmed
    await p.waitForFunction(async (key) => {
      const status = await fetch('/status', { headers: { 'X-Bridge': key } })
      return (await status.json()).output.includes('测试回调，开始跟随')
    }, token)
    const lateConfirm = p.waitForResponse((r) => r.url().endsWith('/confirm')).catch(() => null)
    try {
      const stopped = p.waitForResponse((r) => r.url().endsWith('/stop'), { timeout: 2500 })
      await p.click('#stopRun')
      assert.equal((await stopped).status(), 200)
      await p.waitForSelector('#startRun')
    } finally {
      release()
    }
    assert.ok(await lateConfirm)
    await p.waitForSelector('#startRun')
    await checkLock(false)
    assert.match(await p.innerText('#termLog'), /测试回调收到 SIGINT/)
    // A stop reaching the bridge before the start must invalidate that start.
    const canceled = { 'X-Start-Id': 'canceled' }
    assert.equal((await post('/stop', 2, canceled)).status(), 200)
    assert.equal((await post('/start', 2, canceled)).status(), 409)
    await p.reload()
    await p.waitForSelector('#load', { state: 'detached' })
    await p.click('#live')
    await p.waitForSelector('#startRun:enabled')
    let releaseStart, started
    const startGate = new Promise((resolve) => {
      releaseStart = resolve
    })
    const startAccepted = new Promise((resolve) => {
      started = resolve
    })
    await p.route('**/start', async (route) => {
      const response = await route.fetch()
      started()
      await startGate
      await route.fulfill({ response })
    })
    await p.click('#startRun')
    await startAccepted
    try {
      assert.equal((await post('/stop', 3, canceled)).status(), 409)
      const stopped = p.waitForResponse((r) => r.url().endsWith('/stop'), { timeout: 2500 })
      await p.click('#stopRun')
      assert.equal((await stopped).status(), 200)
    } finally {
      releaseStart()
    }
    await p.waitForSelector('#startRun:enabled')
    await checkLock(false)
    await p.unroute('**/start')
    await p.click('#startRun')
    await p.waitForSelector('#confirmRun', { timeout: 24000 })
    await p.click('#stopRun')
    await p.waitForSelector('#startRun')
    assert.doesNotMatch(await p.locator('#termLog').textContent(), /测试回调/)
    await checkLock(false)
    assert.deepEqual(errors, [])
    console.log('PASS')
  } finally {
    await browser?.close()
    server.kill()
    fs.rmSync(root, { recursive: true, force: true })
  }
})().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
