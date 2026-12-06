package com.edge.speakerid.core

/**
 * Turns a continuous 16 kHz sample stream into analysis windows (pure logic, no Android).
 *
 * * Keeps the last [windowSamples] of audio; every [hopSamples] of new audio it
 *   evaluates the window.
 * * The noise floor is tracked over the last [floorHistoryFrames] 20 ms frames
 *   (10th percentile), i.e. the same relative gate as the Python pipeline but
 *   with a running floor instead of a per-file one.
 * * Only windows passing the speech gate are returned for embedding, mirroring
 *   how calibration excluded mostly-silent windows.
 */
class LivePipeline(
    val windowSamples: Int,
    val hopSamples: Int,
    val minSpeechRatio: Float,
    private val floorHistoryFrames: Int = 500, // 10 s
) {
    init {
        require(windowSamples >= AudioQuality.FRAME && hopSamples > 0)
    }

    sealed class Event {
        data class Window(val samples: FloatArray, val report: AudioQuality.Report) : Event()
        data class Rejected(val report: AudioQuality.Report) : Event()
    }

    private val ring = FloatArray(windowSamples)
    private var filled = 0
    private var writePos = 0
    private var sinceLast = 0

    private val frameCarry = FloatArray(AudioQuality.FRAME)
    private var carryLen = 0
    private val levels = FloatArray(floorHistoryFrames)
    private var levelCount = 0
    private var levelPos = 0

    fun reset() {
        filled = 0; writePos = 0; sinceLast = 0; carryLen = 0; levelCount = 0; levelPos = 0
    }

    /** 10th percentile of the recent frame levels (order is irrelevant for a percentile). */
    fun noiseFloorDb(): Float? =
        if (levelCount == 0) null else AudioQuality.percentile(levels.copyOf(levelCount), 10.0)

    /** Feed new samples; returns zero or more events (one per completed hop). */
    fun feed(chunk: FloatArray): List<Event> {
        val events = mutableListOf<Event>()
        for (v in chunk) {
            ring[writePos] = v
            writePos = (writePos + 1) % windowSamples
            if (filled < windowSamples) filled++
            frameCarry[carryLen++] = v
            if (carryLen == AudioQuality.FRAME) {
                levels[levelPos] = AudioQuality.rmsDb(frameCarry, 0, AudioQuality.FRAME)
                levelPos = (levelPos + 1) % floorHistoryFrames
                if (levelCount < floorHistoryFrames) levelCount++
                carryLen = 0
            }
            sinceLast++
            if (filled == windowSamples && sinceLast >= hopSamples) {
                sinceLast = 0
                events += evaluate()
            }
        }
        return events
    }

    private fun snapshot(): FloatArray {
        val out = FloatArray(windowSamples)
        val tail = windowSamples - writePos
        System.arraycopy(ring, writePos, out, 0, tail)
        System.arraycopy(ring, 0, out, tail, writePos)
        return out
    }

    private fun evaluate(): Event {
        val w = snapshot()
        val rep = AudioQuality.check(w, noiseFloorDb(), minSpeechRatio)
        return if (rep.ok && rep.speechRatio >= minSpeechRatio) Event.Window(w, rep) else Event.Rejected(rep)
    }
}

/**
 * Stabilises the displayed label: a label is shown once it wins [agree] of the
 * last [history] analysed windows. Rejected (silent) windows don't vote; after
 * [silenceResetWindows] consecutive silent windows the display resets.
 */
class DecisionSmoother(
    private val history: Int = 3,
    private val agree: Int = 2,
    private val silenceResetWindows: Int = 3,
) {
    private val recent = ArrayDeque<String>()
    private var silentRun = 0
    var current: String? = null
        private set

    fun onDecision(label: String): String? {
        silentRun = 0
        recent.addLast(label)
        while (recent.size > history) recent.removeFirst()
        val top = recent.groupingBy { it }.eachCount().maxByOrNull { it.value }
        if (top != null && top.value >= agree) current = top.key
        return current
    }

    fun onSilence(): String? {
        if (++silentRun >= silenceResetWindows) { recent.clear(); current = null }
        return current
    }

    fun reset() { recent.clear(); silentRun = 0; current = null }
}
