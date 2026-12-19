// Joint order is leader J1–J6, then follower J1–J6. All internal poses are radians.
export const rad = Math.PI / 180
const keys = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
const arms = ['leader','follower']

export function localRanges(model, spans) {
  if (!Array.isArray(spans) || spans.length !== 12 ||
      !spans.every(n => Number.isInteger(n) && n > 0 && n <= 4095)) return null
  return model.map((range, i) => {
    if (i % 6 === 5) return range
    const half = Math.PI * spans[i] / 4095
    return [-half, half]
  })
}

export function radians(value, i, model, legacy = false, measured = false) {
  if (!Number.isFinite(value)) throw Error('关节反馈缺失或无效')
  const [lo, hi] = model[i]
  if (i % 6 === 5) {
    // Follower feedback can include the controller's small J6 endpoint tolerance.
    const margin = measured && i === 11 ? 1 : 0
    if (value < -margin || value > 100 + margin) throw Error('J6 开度超出范围')
    return lo + (hi - lo) * value / 100
  }
  if (legacy) {
    if (Math.abs(value) > 100) throw Error('旧版归一化值须在 ±100 内')
    return value * (value < 0 ? -lo : hi) / 100
  }
  if (Math.abs(value) > 180) throw Error('关节角度超出单圈范围')
  return value * rad
}

export function parseRecording(text, isLog, model, legacy) {
  const lines = text.trim().split(/\r?\n/)
  let ids, degrees = false
  if (!isLog) {
    const header = lines.shift().replaceAll('"','').split(',').map(s => s.trim())
    degrees = header.includes('state_ns')
    const columns = degrees
      ? ['state_ns', ...['leader_', 'state_'].flatMap(p => keys.map(k => p + k))]
      : ['sim_s', ...arms.flatMap(p => keys.map((_,i) => p + '_j' + (i+1) + '_rad'))]
    ids = columns.map(k => header.indexOf(k))
    if (ids.includes(-1)) throw Error('缺少时间或双臂反馈列')
  }
  const frames = [], unsent = new Set()
  let start, skipped = 0
  for (const [lineNo, line] of lines.entries()) {
    try {
      let stamp, pose
      if (isLog) {
        const row = JSON.parse(line)
        if (row.event === 'start' && row.units && !row.units.includes('J1-J5 degrees')) {
          throw Error('日志角度单位不兼容')
        }
        if (row.event !== 'frame') continue
        // Failed samples may have only partial telemetry. Never substitute a command for feedback.
        const values = arms.flatMap(arm => keys.map((_,i) => row[arm]?.['J'+(i+1)]))
        if (values.includes(undefined) && row.write_ok === false) { skipped++; continue }
        stamp = row.elapsed_ms
        pose = values.map((v,i) => radians(v,i,model,false,true))
        if (row.write_ok === false) unsent.add(frames.length)
      } else {
        const cells = line.split(',')
        const values = ids.map(i => cells[i]?.trim() ? Number(cells[i]) : NaN)
        stamp = values.shift()
        pose = values.map((v,i) => degrees ? radians(v,i,model,legacy) : v)
        // Simulation CSV stores radians. Preserve slight solver overshoot near stops.
        if (!degrees && pose.some((v,i) => !Number.isFinite(v) ||
            (i%6===5 ? v < model[i][0]-.05 || v > model[i][1]+.05 : Math.abs(v)>Math.PI+.05))) {
          throw Error('仿真弧度无效或超出单圈范围')
        }
      }
      start ??= stamp
      const t = (stamp-start) / (isLog ? 1000 : degrees ? 1e9 : 1)
      if (!Number.isFinite(stamp) || (frames.length && t <= frames.at(-1)[0])) throw Error('时间须严格递增')
      frames.push([t, ...pose])
    } catch (err) {
      throw Error('第 ' + (lineNo + (isLog ? 1 : 2)) + ' 行，' + (err instanceof SyntaxError ? 'JSON 无效' : err.message))
    }
  }
  if (!frames.length) throw Error('没有完整的双臂反馈')
  return {frames, unsent, skipped}
}
