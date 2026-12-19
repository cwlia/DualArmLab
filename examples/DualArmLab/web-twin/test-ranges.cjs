// Use synthetic spans. No hardware, local calibration, or personal log files are required.
const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const { chromium } = require('playwright')

async function test() {
  const { localRanges, parseRecording, radians } = await import('./feedback.mjs')
  const html = readFileSync('DualArmLab.html', 'utf8')
  const model = JSON.parse(html.match(/"limits": (\[\[.*?\]\])/)[1])
  const spans = [2500, 2400, 2200, 2340, 4095, 1300, 2520, 2380, 2250, 2360, 4095, 1400]
  assert.equal(localRanges(model, spans.slice(1)), null)
  assert.equal(localRanges(model, [0, ...spans.slice(1)]), null)
  assert.throws(() => radians(181, 3, model))
  assert.throws(() => radians(120, 3, model, true))
  assert.throws(() => radians(-1, 11, model))
  assert.ok(radians(-0.2, 11, model, false, true) < model[11][0])
  const joints = {J1:0, J2:-105, J3:88, J4:-102.55, J5:0, J6:25}
  const frame = {event:'frame', leader:joints, follower:{...joints,J4:99.43}, elapsed_ms:85, write_ok:true}
  const lines = rows => rows.map(row => JSON.stringify(row)).join('\n')
  const log = lines([{event:'start'}, frame, {...frame,elapsed_ms:125,write_ok:false},
    {event:'frame',write_ok:false}, {event:'stop'}])
  const data = parseRecording(log, true, model, true)
  assert.equal(data.skipped, 1)
  assert.equal(data.frames[1][0], .04)
  assert.ok(data.unsent.has(1))
  assert.throws(() => parseRecording(lines([frame,frame]),true,model,false), /时间/)
  assert.throws(() => parseRecording(lines([{...frame,leader:{}}]),true,model,false), /缺失/)
  const browser = await chromium.launch({args:['--enable-unsafe-swiftshader']})
  try {
    const page = await browser.newPage()
    const errors = []
    page.on('pageerror',e => errors.push(e.message))
    await page.route('http://127.0.0.1/',route => route.fulfill({
      contentType:'text/html; charset=utf-8',
      body:html.replace('<html ', "<html data-spans='" + JSON.stringify(spans) + "' "),
    }))
    await page.goto('http://127.0.0.1/')
    await page.waitForSelector('#axes input')
    const axes = page.locator('#axes input')
    const readings = () => page.locator('#axes output').evaluateAll(nodes => nodes.map(n => +n.value))
    assert.equal(await page.inputValue('#profile'),'local')
    assert.ok(Math.abs(+(await axes.nth(3).getAttribute('max')) - 2340*180/4095) < 1e-6)
    await page.click('#zero')
    assert.deepEqual(await readings(),[0,0,0,0,0,0,0,0,0,0,50,50])
    await axes.nth(1).fill('-105.4')
    await axes.nth(3).fill('101')
    await page.waitForFunction(() => +document.querySelectorAll('#axes output')[6].value === 101)
    assert.match(await page.innerText('#msg'),/J2/)
    await page.uncheck('#link')
    await page.selectOption('#arm',{index:1})
    assert.ok(Math.abs(+(await axes.nth(1).inputValue()) + 2380*180/4095) < 1e-6)
    assert.ok(Math.abs(+(await axes.nth(3).getAttribute('max')) - 2360*180/4095) < 1e-6)
    await page.selectOption('#profile','model')
    assert.ok(Math.abs(+(await axes.nth(3).inputValue())-95) < .01)
    await page.setInputFiles('#file',{name:'demo.jsonl',mimeType:'application/json',buffer:Buffer.from(log)})
    await page.waitForFunction(() => document.querySelector('#title').textContent === 'demo.jsonl')
    assert.deepEqual((await readings()).slice(6,8),[-102.55,99.43])
    assert.match(await page.innerText('#error'),/主臂 J4/)
    await page.fill('#time','1')
    assert.match(await page.innerText('#error'),/写入未确认/)
    await page.click('#manual')
    assert.ok(Math.abs(+(await axes.nth(3).inputValue())-95) < .01)
    await page.click('#history')
    assert.deepEqual((await readings()).slice(6,8),[-102.55,99.43])
    assert.deepEqual(errors,[])
    console.log('PASS: calibrated ranges, follower limits, reference pose, JSONL replay and mode changes')
  } finally {
    await browser.close()
  }
}
test().catch(e=>{console.error(e);process.exitCode=1})
