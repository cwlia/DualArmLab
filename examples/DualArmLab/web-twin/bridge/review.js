const windowEl = el('cameraWindow'),
  picker = el('clipPicker'),
  cams = ['wrist', 'top']
el('scene').append(windowEl)
const videos = cams.map((c) => el(c + 'Video'))
const timeLabel = (name) =>
  name.slice(0, 10) + '  ' + name.slice(11, 19).replaceAll('-', ':') + '.' + name.slice(20, 23)
const info = (message) => {
  el('reviewInfo').textContent = message
}
let current = '',
  lastState = '',
  selected = null,
  generation = 0,
  inventory = [],
  moving = false
guide.insertAdjacentHTML(
  'beforeend',
  '<p><b>查看摄像头数据</b>　采集中查看有延迟的双摄片段，停止后可回放原片。关闭窗口默认保留。移出的录像可在轮次下拉框中选中后恢复，关节日志不变。</p>',
)
function unload() {
  generation++
  el('confirmDiscard').close()
  for (const v of videos) {
    v.pause()
    v.onerror = v.onloadedmetadata = null
    if (v.src.startsWith('blob:')) URL.revokeObjectURL(v.src)
    v.removeAttribute('src')
    v.load()
  }
}
function closeWindow() {
  unload()
  windowEl.hidden = true
  el('reviewToggle').setAttribute('aria-expanded', 'false')
  el('reviewToggle').textContent = '查看摄像头数据'
}
function reviewState(s) {
  current = s.clip
  const next = s.run + '-' + s.active + '-' + current
  if (next === lastState) return
  lastState = next
  if (s.active) el('reviewNotice').hidden = true
  if (!windowEl.hidden) openWindow()
}
function notice(message) {
  el('reviewNotice').textContent = message
  el('reviewNotice').hidden = false
}
async function openWindow(prefer = current) {
  unload()
  const id = generation
  selected = null
  windowEl.hidden = false
  el('reviewToggle').setAttribute('aria-expanded', 'true')
  el('reviewToggle').textContent = '返回实机视图'
  picker.replaceChildren()
  picker.hidden = true
  el('reviewActions').hidden = el('cameras').hidden = true
  el('reviewTitle').textContent = active ? '采集预览' : '双摄回放'
  if (active) {
    if (!current) {
      info('等待原程序创建本轮录像目录…')
      return
    }
    displayClip({ name: current, cameras: cams, discarded: false })
    return
  }
  info('正在检查本地录像…')
  try {
    const res = await fetch('/recordings', { headers: { 'X-Bridge': key }, cache: 'no-store' })
    const data = await res.json()
    if (id !== generation) return
    if (!res.ok) throw Error(data.error)
    inventory = data.clips
    if (!inventory.length) {
      info('暂无可回放的录像。请检查双摄是否连接并成功录制。')
      return
    }
    if (prefer && !inventory.some((c) => c.name === prefer)) {
      picker.add(new Option('本轮没有录像，请选择历史轮次', ''))
    }
    for (const c of inventory) {
      const label = (c.discarded ? '待恢复 · ' : c.name === current ? '本轮 · ' : '') + timeLabel(c.name)
      picker.add(new Option(label, c.name))
    }
    picker.hidden = false
    if (prefer && inventory.some((c) => c.name === prefer)) picker.value = prefer
    if (!picker.value) {
      info('本轮未生成可回放的视频。')
      return
    }
    picker.onchange()
  } catch (e) {
    if (id === generation) info('无法读取录像列表。' + e.message)
  }
}
picker.onchange = () => {
  const item = inventory.find((c) => c.name === picker.value)
  if (item) displayClip(item)
  else {
    unload()
    selected = null
    el('reviewActions').hidden = el('cameras').hidden = true
    info('本轮没有录像。')
  }
}
// Only read completed MP4 fragments. Never reopen a camera or touch the control loop.
async function preview(cam, id, name) {
  const v = el(cam + 'Video'),
    label = el(cam + 'Info')
  let previous = '',
    stamp = performance.now()
  while (id === generation) {
    try {
      const response = await fetch('/preview/' + key + '/' + name + '/' + cam, {
        cache: 'no-store',
        signal: AbortSignal.timeout(3500),
      })
      if (id !== generation) return
      if (response.status === 200 && response.headers.get('X-Video-Size') !== previous) {
        const blob = await response.blob()
        if (id !== generation) return
        previous = response.headers.get('X-Video-Size')
        stamp = performance.now()
        if (v.src.startsWith('blob:')) URL.revokeObjectURL(v.src)
        v.onloadedmetadata = () => {
          if (Number.isFinite(v.duration)) v.currentTime = Math.max(0, v.duration - 0.9)
          v.play().catch(() => {})
        }
        v.src = URL.createObjectURL(blob)
        label.textContent = '片段预览'
      } else if (performance.now() - stamp > 4000) label.textContent = '暂无新画面'
    } catch (e) {
      if (id === generation) label.textContent = '暂时无法预览'
    }
    await new Promise((resolve) => setTimeout(resolve, 1050))
  }
}
function displayClip(clip) {
  unload()
  selected = clip
  const { name, discarded, cameras } = clip
  el('cameras').hidden = discarded
  el('reviewActions').hidden = active
  for (const id of ['playPair', 'rewindPair', 'keepClip', 'discardClip']) el(id).hidden = discarded
  el('restoreClip').hidden = !discarded
  if (discarded) {
    info('已移出该轮录像。恢复后可以回放，原始运动日志未移动。')
    return
  }
  info(
    active
      ? '仅预览已写入的双摄片段，画面有延迟。停止采集后可回放和选择是否保留。'
      : '两路原片可分别拖动进度条，也可同时播放。关闭窗口默认保留。',
  )
  for (const cam of cams) {
    const v = el(cam + 'Video'),
      label = el(cam + 'Info')
    v.controls = !active
    label.textContent = active ? '等待画面' : cam + '.mp4'
    v.onerror = () => {
      if (v.hasAttribute('src')) label.textContent = '视频无法播放'
    }
    if (active) preview(cam, generation, name)
    else if (cameras.includes(cam)) v.src = '/video/' + key + '/' + name + '/' + cam
    else label.textContent = '未录到画面'
  }
}
function pairLabel() {
  el('playPair').textContent = videos.some((v) => !v.paused) ? '全部暂停' : '同时播放'
}
for (const v of videos) v.onplay = v.onpause = pairLabel
el('playPair').onclick = () => {
  const pause = videos.some((v) => !v.paused)
  for (const v of videos)
    if (v.hasAttribute('src')) {
      if (pause) v.pause()
      else v.play().catch(() => info('有原片无法播放，请检查文件及浏览器解码支持。'))
    }
}
el('rewindPair').onclick = () =>
  videos.forEach((v) => {
    v.pause()
    if (v.readyState) v.currentTime = 0
  })
el('reviewToggle').onclick = () => (windowEl.hidden ? openWindow() : closeWindow())
el('closeReview').onclick = closeWindow
el('keepClip').onclick = () => {
  notice('已保留 ' + timeLabel(selected.name) + ' 的原片和时间戳。')
  closeWindow()
}
el('discardClip').onclick = () => {
  videos.forEach((v) => v.pause())
  el('discardName').textContent = '所选轮次　' + selected.name
  el('confirmDiscard').showModal()
}
el('cancelDiscard').onclick = () => el('confirmDiscard').close()
async function moveClip(action) {
  if (!selected || active || moving) return
  const name = selected.name,
    original = run
  moving = true
  unload()
  const id = generation
  picker.disabled = el('reviewActions').hidden = true
  info('正在处理本轮录像…')
  try {
    const res = await fetch('/' + action, {
      method: 'POST',
      headers: { 'X-Bridge': key, 'X-Run': String(original), 'X-Clip': name },
      signal: AbortSignal.timeout(6000),
    })
    const result = await res.json()
    if (!res.ok) throw Error(result.error)
    if (id !== generation) return
    notice((action === 'discard' ? '已移出，可恢复 · ' : '已恢复 · ') + timeLabel(name))
    await openWindow(name)
  } catch (e) {
    if (id === generation) {
      await openWindow(name)
      info('请核对文件状态。' + e.message)
    }
  } finally {
    moving = false
    picker.disabled = false
  }
}
el('doDiscard').onclick = () => moveClip('discard')
el('restoreClip').onclick = () => moveClip('restore')
