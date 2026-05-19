/* static/app.js — TTS Web UI: SSE streaming + Web Audio playback */

// ---- DOM refs ----
const textarea = document.getElementById('text');
const langSelect = document.getElementById('lang');
const voiceSelect = document.getElementById('voice');
const speedSlider = document.getElementById('speed');
const speedLabel = document.getElementById('speedLabel');
const synthesizeBtn = document.getElementById('synthesizeBtn');
const statusEl = document.getElementById('status');
const playCard = document.getElementById('playCard');
const progressBar = document.getElementById('progressBar');
const progressLabel = document.getElementById('progressLabel');
const segmentsEl = document.getElementById('segments');

// ---- Audio ----
const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
const playQueue = [];
let isPlaying = false;
let totalDuration = 0;
let playedDuration = 0;

// ---- State ----
const STATE = { IDLE: 'idle', LOADING: 'loading', PLAYING: 'playing', DONE: 'done', ERROR: 'error' };
let state = STATE.IDLE;

// ---- Voice map (language → voices) ----
const LANG_VOICES = {
    a: ['af_heart','af_bella','af_nicole','af_sarah','af_sky','am_michael','am_adam'],
    b: ['bf_emma','bf_isabella','bf_alice','bf_lily','bm_george','bm_lewis'],
    j: ['jf_alpha','jf_gongitsune','jf_nezumi','jf_tebukuro','jm_kumo'],
    z: ['zf_xiaoxiao','zf_xiaobei','zf_xiaoni','zf_xiaoyi','zm_yunjian','zm_yunxi'],
};

// ---- Init ----
function initVoiceList() {
    populateVoices(langSelect.value);
}
function populateVoices(lang) {
    const voices = LANG_VOICES[lang] || [];
    voiceSelect.innerHTML = voices.map(v => `<option value="${v}">${v}</option>`).join('');
}
langSelect.addEventListener('change', () => { populateVoices(langSelect.value); });
speedSlider.addEventListener('input', () => {
    speedLabel.textContent = parseFloat(speedSlider.value).toFixed(1) + 'x';
});

// ---- Core: synthesize & stream ----
async function synthesizeAndPlay() {
    if (!textarea.value.trim()) return;
    setState(STATE.LOADING);
    resetUI();

    const body = JSON.stringify({
        text: textarea.value.trim(),
        lang: langSelect.value,
        voice: voiceSelect.value,
        speed: parseFloat(speedSlider.value),
    });

    try {
        const resp = await fetch('/tts/sse', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body,
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';

        while (true) {
            const { done, value } = await reader.read();
            buf += decoder.decode(value || new Uint8Array(), { stream: !done });
            const lines = buf.split('\n');
            buf = lines.pop() || '';  // keep incomplete line

            for (const line of lines) {
                const trimmed = line.trim();
                if (!trimmed.startsWith('data: ')) continue;
                if (trimmed.includes('[DONE]')) { setState(STATE.DONE); return; }

                try {
                    const chunk = JSON.parse(trimmed.slice(6));
                    if (chunk.error) throw new Error(chunk.error);
                    addSegment(chunk);
                    if (chunk.audio_b64) await playChunk(chunk.audio_b64);
                } catch (e) {
                    if (e instanceof SyntaxError) continue; // incomplete JSON in buffered line
                    throw e;
                }
            }
        }
    } catch (e) {
        console.error(e);
        setState(STATE.ERROR, e.message);
    }
}

// ---- Web Audio playback ----
function base64ToArrayBuffer(b64) {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes.buffer;
}

async function playChunk(audioB64) {
    const buf = base64ToArrayBuffer(audioB64);
    const audioBuffer = await audioCtx.decodeAudioData(buf);
    playQueue.push(audioBuffer);
    if (!isPlaying) dequeueAndPlay();
}

function dequeueAndPlay() {
    if (playQueue.length === 0) { isPlaying = false; return; }
    isPlaying = true;
    const source = audioCtx.createBufferSource();
    source.buffer = playQueue.shift();
    source.connect(audioCtx.destination);
    const dur = source.buffer.duration;
    source.onended = () => {
        playedDuration += dur;
        updateProgress();
        dequeueAndPlay();
    };
    source.start(0);
}

// ---- UI helpers ----
function setState(newState, msg) {
    state = newState;
    const map = {
        [STATE.IDLE]:    ['就绪', false],
        [STATE.LOADING]: ['⏳ 正在合成...', true],
        [STATE.PLAYING]: ['🔊 正在播放...', true],
        [STATE.DONE]:    ['✓ 完成', false],
        [STATE.ERROR]:   [`✗ ${msg || '错误'}`, false],
    };
    const [text, disabled] = map[newState] || [newState, false];
    statusEl.textContent = text;
    synthesizeBtn.disabled = disabled;
    if (newState === STATE.DONE || newState === STATE.ERROR) {
        setTimeout(() => { if (state === newState) setState(STATE.IDLE); }, 3000);
    }
}

function resetUI() {
    playCard.style.display = 'block';
    segmentsEl.innerHTML = '';
    progressBar.style.width = '0%';
    progressLabel.textContent = '';
    playQueue.length = 0;
    isPlaying = false;
    totalDuration = 0;
    playedDuration = 0;
}

function addSegment(chunk) {
    totalDuration += chunk.duration || 0;
    const div = document.createElement('div');
    div.className = 'segment';
    div.innerHTML = `
        <span class="indicator">⬤</span>
        <span class="graphemes">${esc(chunk.graphemes || '')}</span>
        <span class="phonemes">${esc(chunk.phonemes || '')}</span>
        <span class="duration">${(chunk.duration || 0).toFixed(1)}s</span>
    `;
    segmentsEl.appendChild(div);
    segmentsEl.scrollTop = segmentsEl.scrollHeight;
}
function updateProgress() {
    const pct = totalDuration > 0 ? Math.min(100, (playedDuration / totalDuration) * 100) : 0;
    progressBar.style.width = pct + '%';
    progressLabel.textContent = `${playedDuration.toFixed(1)}s / ${totalDuration.toFixed(1)}s`;
}
function esc(s) { return (s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

// ---- Boot ----
synthesizeBtn.addEventListener('click', synthesizeAndPlay);
initVoiceList();
