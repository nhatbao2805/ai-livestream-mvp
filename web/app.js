(() => {
  'use strict';

  const DEFAULT_ICE_SERVERS = [{ urls: ['stun:stun.l.google.com:19302'] }];
  const ICE_GATHER_TIMEOUT_MS = 2500;
  const STATS_POLL_INTERVAL_MS = 1000;

  const state = {
    pc: null,
    remoteStream: null,
    sessionId: null,
    webrtcState: 'idle', // idle | connecting | connected | failed
    iceServers: DEFAULT_ICE_SERVERS,
    statsTimer: null,
    prevVideoFrames: null,
    prevVideoTimestamp: null,
  };

  // === DOM References ===
  const dom = {
    studioMeta: document.getElementById('studioMeta'),
    ltUrlInput: document.getElementById('ltUrlInput'),
    ttsUrlInput: document.getElementById('ttsUrlInput'),
    tunnelForm: document.getElementById('tunnelForm'),
    saveTunnelBtn: document.getElementById('saveTunnelBtn'),
    connectBtn: document.getElementById('connectBtn'),

    ttsStatusPill: document.getElementById('ttsStatusPill'),
    ttsStatusText: document.getElementById('ttsStatusText'),
    ltStatusPill: document.getElementById('ltStatusPill'),
    ltStatusText: document.getElementById('ltStatusText'),
    webrtcStatusPill: document.getElementById('webrtcStatusPill'),
    webrtcStatusText: document.getElementById('webrtcStatusText'),

    metricLlmMs: document.getElementById('metricLlmMs'),
    metricRttMs: document.getElementById('metricRttMs'),
    metricFps: document.getElementById('metricFps'),

    alertBanner: document.getElementById('alertBanner'),
    alertTitle: document.getElementById('alertTitle'),
    alertDetail: document.getElementById('alertDetail'),
    dismissAlertBtn: document.getElementById('dismissAlertBtn'),

    avatarVideo: document.getElementById('avatarVideo'),
    videoPlaceholder: document.getElementById('videoPlaceholder'),
    interruptBtn: document.getElementById('interruptBtn'),
    muteBtn: document.getElementById('muteBtn'),
    sessionIdReadout: document.getElementById('sessionIdReadout'),

    tabMode1: document.getElementById('tabMode1'),
    tabMode2: document.getElementById('tabMode2'),
    panelMode1: document.getElementById('panelMode1'),
    panelMode2: document.getElementById('panelMode2'),

    scriptForm: document.getElementById('scriptForm'),
    scriptInput: document.getElementById('scriptInput'),
    scriptWordCount: document.getElementById('scriptWordCount'),
    scriptInterruptCheck: document.getElementById('scriptInterruptCheck'),
    speakBtn: document.getElementById('speakBtn'),
    speakFeedback: document.getElementById('speakFeedback'),
    scriptSampleBtns: document.querySelectorAll('.script-sample-btn'),

    commentForm: document.getElementById('commentForm'),
    viewerNameInput: document.getElementById('viewerNameInput'),
    commentInput: document.getElementById('commentInput'),
    commentInterruptCheck: document.getElementById('commentInterruptCheck'),
    sendCommentBtn: document.getElementById('sendCommentBtn'),
    commentSampleBtns: document.querySelectorAll('.comment-sample-btn'),
    chatLog: document.getElementById('chatLog'),
    chatEmptyState: document.getElementById('chatEmptyState'),
    clearLogBtn: document.getElementById('clearLogBtn'),
  };

  // === Utilities ===
  function showAlert(level, title, detail) {
    dom.alertBanner.dataset.level = level;
    dom.alertTitle.textContent = title;
    dom.alertDetail.textContent = detail || '';
    dom.alertBanner.hidden = false;
  }

  function hideAlert() {
    dom.alertBanner.hidden = true;
  }

  function hasSessionId() {
    return state.sessionId !== null && state.sessionId !== undefined && state.sessionId !== '';
  }

  function formatShortSessionId(sid) {
    if (sid === null || sid === undefined || sid === '') {
      return 'Chưa kết nối';
    }
    const str = String(sid);
    if (str.length <= 14) {
      return str;
    }
    return `${str.slice(0, 8)}…${str.slice(-4)}`;
  }

  function formatTimeNow() {
    const now = new Date();
    return now.toLocaleTimeString('vi-VN', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  }

  async function apiJson(url, options = {}) {
    const response = await fetch(url, {
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {}),
      },
      ...options,
    });

    let payload = null;
    try {
      payload = await response.json();
    } catch (_) {
      payload = null;
    }

    if (!response.ok) {
      const detail =
        (payload && (payload.detail || payload.error || payload.message)) ||
        `HTTP ${response.status}`;
      const err = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
      err.status = response.status;
      err.payload = payload;
      throw err;
    }

    return payload;
  }

  // === UI State Updaters ===
  function setServicePill(pillEl, textEl, label, online, rttMs) {
    pillEl.dataset.state = online ? 'online' : 'offline';
    if (online) {
      const suffix = typeof rttMs === 'number' && Number.isFinite(rttMs)
        ? ` (${Math.round(rttMs)} ms)`
        : '';
      textEl.textContent = `${label}: Online${suffix}`;
    } else {
      textEl.textContent = `${label}: Offline`;
    }
  }

  function setWebRTCState(nextState) {
    state.webrtcState = nextState;
    dom.webrtcStatusPill.dataset.state = nextState;
    dom.webrtcStatusText.textContent = `WebRTC: ${nextState}`;

    const isActive = nextState === 'connecting' || nextState === 'connected';
    dom.connectBtn.textContent = isActive ? 'Ngắt kết nối' : 'Kết nối WebRTC';
    dom.connectBtn.classList.toggle('btn-danger', isActive);
    dom.connectBtn.classList.toggle('btn-primary', !isActive);

    dom.videoPlaceholder.hidden = nextState === 'connected';
    dom.interruptBtn.disabled = !hasSessionId();
  }

  function setSessionId(sid) {
    state.sessionId = sid !== undefined && sid !== null && sid !== '' ? sid : null;
    dom.sessionIdReadout.textContent = formatShortSessionId(state.sessionId);
    dom.sessionIdReadout.title = hasSessionId() ? String(state.sessionId) : 'Chưa kết nối';
    dom.interruptBtn.disabled = !hasSessionId();
  }

  function updateMuteButton() {
    const isMuted = Boolean(dom.avatarVideo.muted);
    dom.muteBtn.textContent = isMuted ? 'Bật tiếng' : 'Tắt tiếng';
    dom.muteBtn.setAttribute('aria-pressed', String(isMuted));
  }

  function updateWordCount() {
    const text = dom.scriptInput.value.trim();
    const words = text ? text.split(/\s+/).length : 0;
    dom.scriptWordCount.textContent = `${words} từ`;
  }

  // === Config & Status ===
  async function loadConfig() {
    try {
      const cfg = await apiJson('/api/config', { method: 'GET' });
      if (cfg.colab_livetalking_url) {
        dom.ltUrlInput.value = cfg.colab_livetalking_url;
      }
      if (cfg.colab_tts_url) {
        dom.ttsUrlInput.value = cfg.colab_tts_url;
      }
      if (Array.isArray(cfg.ice_servers) && cfg.ice_servers.length > 0) {
        state.iceServers = cfg.ice_servers;
      }
      const avatarId = cfg.avatar_id || 'host_vn_01';
      const voiceName = cfg.voice_name || 'user_clone';
      const geminiLabel = cfg.gemini_model
        ? ` · LLM: ${cfg.gemini_model}${cfg.gemini_configured === false ? ' (chưa có API key)' : ''}`
        : '';
      dom.studioMeta.textContent = `Avatar: ${avatarId} · Giọng: ${voiceName}${geminiLabel}`;
      return cfg;
    } catch (err) {
      showAlert('error', 'Không thể tải cấu hình từ Orchestrator', err.message);
      return null;
    }
  }

  async function refreshStatus() {
    try {
      const status = await apiJson('/api/status', { method: 'GET' });
      const ttsOnline = Boolean(status.tts && status.tts.online);
      const ltOnline = Boolean(status.livetalking && status.livetalking.online);

      setServicePill(dom.ttsStatusPill, dom.ttsStatusText, 'TTS', ttsOnline, status.tts?.rtt_ms);
      setServicePill(dom.ltStatusPill, dom.ltStatusText, 'LiveTalking', ltOnline, status.livetalking?.rtt_ms);

      // Show server ping RTT when WebRTC is not connected yet
      if (state.webrtcState !== 'connected') {
        const pingRtt = status.livetalking?.rtt_ms ?? status.tts?.rtt_ms;
        if (typeof pingRtt === 'number' && Number.isFinite(pingRtt)) {
          dom.metricRttMs.textContent = `${Math.round(pingRtt)} ms`;
        }
      }
      return status;
    } catch (err) {
      setServicePill(dom.ttsStatusPill, dom.ttsStatusText, 'TTS', false, null);
      setServicePill(dom.ltStatusPill, dom.ltStatusText, 'LiveTalking', false, null);
      showAlert('error', 'Không thể kiểm tra trạng thái Colab Tunnel', err.message);
      return null;
    }
  }

  async function handleSaveTunnel(event) {
    event.preventDefault();
    hideAlert();

    const colab_livetalking_url = dom.ltUrlInput.value.trim();
    const colab_tts_url = dom.ttsUrlInput.value.trim();

    if (!colab_livetalking_url || !colab_tts_url) {
      showAlert(
        'warn',
        'Thiếu đường dẫn Colab Tunnel',
        'Vui lòng nhập đầy đủ cả COLAB_LIVETALKING_URL và COLAB_TTS_URL (bắt đầu bằng https:// hoặc http://).'
      );
      return;
    }

    dom.saveTunnelBtn.disabled = true;
    dom.saveTunnelBtn.textContent = 'Đang kiểm tra...';

    try {
      await apiJson('/api/config/tunnel', {
        method: 'POST',
        body: JSON.stringify({ colab_livetalking_url, colab_tts_url }),
      });

      const status = await refreshStatus();
      if (status && status.tts?.online && status.livetalking?.online) {
        showAlert(
          'ok',
          'Đã lưu cấu hình Tunnel — Cả 2 dịch vụ đều Online',
          'Bạn có thể bấm Kết nối WebRTC để mở luồng phát trực tiếp Avatar.'
        );
      } else {
        showAlert(
          'warn',
          'Đã lưu cấu hình Tunnel nhưng một số dịch vụ chưa Online',
          'Kiểm tra lại Cell 6 (TTS :8001), Cell 7 (LiveTalking :8010) và Cell 8 (cloudflared) trên Google Colab.'
        );
      }
    } catch (err) {
      showAlert('error', 'Lưu cấu hình Tunnel thất bại', err.message);
    } finally {
      dom.saveTunnelBtn.disabled = false;
      dom.saveTunnelBtn.textContent = 'Lưu & Kiểm tra';
    }
  }

  // === WebRTC Telemetry ===
  function stopStatsPolling() {
    if (state.statsTimer) {
      clearInterval(state.statsTimer);
      state.statsTimer = null;
    }
    state.prevVideoFrames = null;
    state.prevVideoTimestamp = null;
    dom.metricFps.textContent = '--';
  }

  function startStatsPolling() {
    stopStatsPolling();
    state.statsTimer = setInterval(async () => {
      if (!state.pc || state.pc.connectionState === 'closed') {
        return;
      }

      try {
        const stats = await state.pc.getStats();
        let fps = null;
        let rttSeconds = null;
        let selectedPairId = null;

        stats.forEach((report) => {
          if (report.type === 'transport' && report.selectedCandidatePairId) {
            selectedPairId = report.selectedCandidatePairId;
          }
        });

        stats.forEach((report) => {
          const mediaKind = report.kind || report.mediaType;
          if (report.type === 'inbound-rtp' && mediaKind === 'video') {
            if (typeof report.framesPerSecond === 'number' && Number.isFinite(report.framesPerSecond)) {
              fps = report.framesPerSecond;
            } else if (typeof report.framesDecoded === 'number') {
              if (state.prevVideoFrames !== null && state.prevVideoTimestamp !== null) {
                const dt = (report.timestamp - state.prevVideoTimestamp) / 1000;
                if (dt > 0) {
                  fps = (report.framesDecoded - state.prevVideoFrames) / dt;
                }
              }
              state.prevVideoFrames = report.framesDecoded;
              state.prevVideoTimestamp = report.timestamp;
            }
          }

          if (report.type === 'candidate-pair') {
            const isSelected = selectedPairId ? report.id === selectedPairId : Boolean(report.nominated);
            if (
              isSelected &&
              report.state === 'succeeded' &&
              typeof report.currentRoundTripTime === 'number' &&
              Number.isFinite(report.currentRoundTripTime)
            ) {
              rttSeconds = report.currentRoundTripTime;
            }
          }
        });

        if (fps !== null) {
          dom.metricFps.textContent = String(Math.round(fps));
        }
        if (rttSeconds !== null) {
          dom.metricRttMs.textContent = `${Math.round(rttSeconds * 1000)} ms`;
        }
      } catch (_) {
        // Ignore transient getStats errors during teardown
      }
    }, STATS_POLL_INTERVAL_MS);
  }

  // === WebRTC Connection Lifecycle ===
  function waitForIceGatheringComplete(pc, timeoutMs) {
    if (pc.iceGatheringState === 'complete') {
      return Promise.resolve();
    }

    return new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        pc.removeEventListener('icegatheringstatechange', onStateChange);
        resolve();
      };

      const onStateChange = () => {
        if (pc.iceGatheringState === 'complete') {
          done();
        }
      };

      const timer = setTimeout(done, timeoutMs);
      pc.addEventListener('icegatheringstatechange', onStateChange);
    });
  }

  function disconnectWebRTC(silent = false) {
    stopStatsPolling();

    if (state.pc) {
      try {
        state.pc.ontrack = null;
        state.pc.oniceconnectionstatechange = null;
        state.pc.onconnectionstatechange = null;
        state.pc.close();
      } catch (_) {
        // Ignore close errors
      }
      state.pc = null;
    }

    state.remoteStream = null;
    dom.avatarVideo.srcObject = null;
    setSessionId(null);
    setWebRTCState('idle');

    if (!silent) {
      hideAlert();
    }
  }

  async function tryPlayVideo() {
    try {
      await dom.avatarVideo.play();
    } catch (err) {
      // Autoplay with sound may be blocked by browser policy; fall back to muted playback
      if (!dom.avatarVideo.muted) {
        dom.avatarVideo.muted = true;
        updateMuteButton();
        try {
          await dom.avatarVideo.play();
          showAlert(
            'warn',
            'Trình duyệt đang tạm tắt tiếng tự động',
            'Nhấn nút "Bật tiếng" bên dưới khung video để nghe giọng nói của Avatar.'
          );
        } catch (_) {
          // User interaction required
        }
      }
    }
  }

  async function connectWebRTC() {
    hideAlert();
    disconnectWebRTC(true);
    setWebRTCState('connecting');

    try {
      // Refresh ICE servers from orchestrator config
      const cfg = await loadConfig();
      const iceServers =
        cfg && Array.isArray(cfg.ice_servers) && cfg.ice_servers.length > 0
          ? cfg.ice_servers
          : state.iceServers;

      const pc = new RTCPeerConnection({ iceServers });
      state.pc = pc;
      state.remoteStream = new MediaStream();

      pc.addTransceiver('video', { direction: 'recvonly' });
      pc.addTransceiver('audio', { direction: 'recvonly' });

      pc.ontrack = (event) => {
        if (event.streams && event.streams[0]) {
          dom.avatarVideo.srcObject = event.streams[0];
        } else {
          state.remoteStream.addTrack(event.track);
          dom.avatarVideo.srcObject = state.remoteStream;
        }
        dom.videoPlaceholder.hidden = true;
        tryPlayVideo();
      };

      const handleStateChange = () => {
        if (state.pc !== pc) return;
        const iceState = pc.iceConnectionState;
        const connState = pc.connectionState;

        if (iceState === 'connected' || iceState === 'completed' || connState === 'connected') {
          setWebRTCState('connected');
          startStatsPolling();
        } else if (iceState === 'failed' || connState === 'failed') {
          setWebRTCState('failed');
          stopStatsPolling();
          showAlert(
            'error',
            'Kết nối WebRTC thất bại (ICE failed)',
            'Mạng Wi-Fi/4G có thể đang chặn UDP. Hãy bổ sung TURN server miễn phí (Metered Open Relay 50GB/tháng hoặc Cloudflare TURN) vào configs/app_config.yaml hoặc biến môi trường TURN_URLS, TURN_USERNAME, TURN_CREDENTIAL rồi thử kết nối lại.'
          );
        } else if (iceState === 'disconnected') {
          setWebRTCState('connecting');
        } else if (iceState === 'closed' || connState === 'closed') {
          setWebRTCState('idle');
          stopStatsPolling();
        }
      };

      pc.oniceconnectionstatechange = handleStateChange;
      pc.onconnectionstatechange = handleStateChange;

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      await waitForIceGatheringComplete(pc, ICE_GATHER_TIMEOUT_MS);

      if (state.pc !== pc) {
        return; // User cancelled while gathering
      }

      const localDesc = pc.localDescription;
      const answer = await apiJson('/api/webrtc/offer', {
        method: 'POST',
        body: JSON.stringify({
          sdp: localDesc.sdp,
          type: localDesc.type,
        }),
      });

      if (state.pc !== pc) {
        return;
      }

      if (!answer || !answer.sdp) {
        throw new Error('Phản hồi /api/webrtc/offer không có SDP hợp lệ.');
      }

      setSessionId(answer.sessionid);
      await pc.setRemoteDescription({
        sdp: answer.sdp,
        type: answer.type || 'answer',
      });
    } catch (err) {
      disconnectWebRTC(true);
      setWebRTCState('failed');
      showAlert(
        'error',
        'Không thể thiết lập kết nối WebRTC',
        `${err.message}. Kiểm tra lại COLAB_LIVETALKING_URL hoặc cấu hình TURN server miễn phí nếu mạng chặn UDP.`
      );
    }
  }

  function handleToggleWebRTC() {
    if (state.webrtcState === 'connecting' || state.webrtcState === 'connected') {
      disconnectWebRTC(false);
    } else {
      connectWebRTC();
    }
  }

  // === Stage Controls ===
  async function handleInterrupt() {
    if (!hasSessionId()) {
      showAlert('warn', 'Chưa có phiên WebRTC', 'Hãy kết nối WebRTC trước khi gửi lệnh dừng nói.');
      return;
    }

    dom.interruptBtn.disabled = true;
    try {
      const res = await apiJson('/api/interrupt', {
        method: 'POST',
        body: JSON.stringify({ sessionid: state.sessionId }),
      });
      const latency = typeof res.latency_ms === 'number' ? ` (${Math.round(res.latency_ms)} ms)` : '';
      dom.speakFeedback.dataset.state = 'ok';
      dom.speakFeedback.textContent = `Đã gửi lệnh dừng nói ngay${latency}.`;
    } catch (err) {
      showAlert('error', 'Gửi lệnh dừng nói thất bại', err.message);
    } finally {
      dom.interruptBtn.disabled = !hasSessionId();
    }
  }

  function handleToggleMute() {
    dom.avatarVideo.muted = !dom.avatarVideo.muted;
    updateMuteButton();
    if (!dom.avatarVideo.muted && dom.avatarVideo.srcObject) {
      dom.avatarVideo.play().catch(() => {});
    }
  }

  // === Tabs ===
  function activateTab(mode) {
    const isMode1 = mode === 1;
    dom.tabMode1.setAttribute('aria-selected', String(isMode1));
    dom.tabMode2.setAttribute('aria-selected', String(!isMode1));
    dom.panelMode1.hidden = !isMode1;
    dom.panelMode2.hidden = isMode1;
  }

  // === Mode 1: Speak Script ===
  async function handleSpeakSubmit(event) {
    event.preventDefault();
    const text = dom.scriptInput.value.trim();

    if (!text) {
      dom.speakFeedback.dataset.state = 'error';
      dom.speakFeedback.textContent = 'Vui lòng nhập nội dung tiếng Việt trước khi bấm Đọc ngay.';
      dom.scriptInput.focus();
      return;
    }

    if (!hasSessionId()) {
      showAlert(
        'warn',
        'Chưa kết nối WebRTC',
        'Vui lòng bấm "Kết nối WebRTC" để nhận sessionid trước khi phát giọng nói lên Avatar.'
      );
      return;
    }

    dom.speakBtn.disabled = true;
    dom.speakBtn.textContent = 'Đang gửi...';
    dom.speakFeedback.dataset.state = '';
    dom.speakFeedback.textContent = 'Đang tổng hợp giọng nói và đẩy sang Avatar...';

    try {
      const res = await apiJson('/api/speak', {
        method: 'POST',
        body: JSON.stringify({
          sessionid: state.sessionId,
          text,
          interrupt: Boolean(dom.scriptInterruptCheck.checked),
        }),
      });
      const latency = typeof res.latency_ms === 'number' ? `${Math.round(res.latency_ms)} ms` : 'xong';
      dom.speakFeedback.dataset.state = 'ok';
      dom.speakFeedback.textContent = `Đã phát kịch bản thành công (${latency}).`;
    } catch (err) {
      dom.speakFeedback.dataset.state = 'error';
      dom.speakFeedback.textContent = `Lỗi phát kịch bản: ${err.message}`;
      showAlert('error', 'Không thể phát kịch bản (Mode 1)', err.message);
    } finally {
      dom.speakBtn.disabled = false;
      dom.speakBtn.textContent = 'Đọc ngay';
    }
  }

  // === Mode 2: Simulate Livestream Comment ===
  function appendChatTurn({ viewerName, comment, replyText, llmMs, ttsMs, totalMs }) {
    if (dom.chatEmptyState) {
      dom.chatEmptyState.hidden = true;
    }

    const turnEl = document.createElement('article');
    turnEl.className = 'chat-turn';

    const headerRow = document.createElement('div');
    headerRow.className = 'chat-viewer-row';

    const viewerEl = document.createElement('span');
    viewerEl.className = 'chat-viewer-name';
    viewerEl.textContent = viewerName;

    const timeEl = document.createElement('span');
    timeEl.className = 'chat-time';
    timeEl.textContent = formatTimeNow();

    headerRow.appendChild(viewerEl);
    headerRow.appendChild(timeEl);

    const commentEl = document.createElement('p');
    commentEl.className = 'chat-comment-text';
    commentEl.textContent = comment;

    const aiBox = document.createElement('div');
    aiBox.className = 'chat-ai-box';

    const aiText = document.createElement('p');
    aiText.className = 'chat-ai-text';
    aiText.textContent = replyText;

    const badgesRow = document.createElement('div');
    badgesRow.className = 'chat-badges';

    if (typeof llmMs === 'number' && Number.isFinite(llmMs)) {
      const llmBadge = document.createElement('span');
      llmBadge.className = 'latency-badge';
      llmBadge.textContent = `LLM ${Math.round(llmMs)} ms`;
      badgesRow.appendChild(llmBadge);
    }

    if (typeof ttsMs === 'number' && Number.isFinite(ttsMs)) {
      const ttsBadge = document.createElement('span');
      ttsBadge.className = 'latency-badge';
      ttsBadge.textContent = `TTS ${Math.round(ttsMs)} ms`;
      badgesRow.appendChild(ttsBadge);
    }

    if (typeof totalMs === 'number' && Number.isFinite(totalMs)) {
      const totalBadge = document.createElement('span');
      totalBadge.className = 'latency-badge';
      totalBadge.textContent = `Tổng ${Math.round(totalMs)} ms`;
      badgesRow.appendChild(totalBadge);
    }

    aiBox.appendChild(aiText);
    aiBox.appendChild(badgesRow);

    turnEl.appendChild(headerRow);
    turnEl.appendChild(commentEl);
    turnEl.appendChild(aiBox);

    dom.chatLog.appendChild(turnEl);
    dom.chatLog.scrollTop = dom.chatLog.scrollHeight;
  }

  function clearChatLog() {
    const turns = dom.chatLog.querySelectorAll('.chat-turn');
    turns.forEach((node) => node.remove());
    if (dom.chatEmptyState) {
      dom.chatEmptyState.hidden = false;
    }
  }

  async function handleCommentSubmit(event) {
    event.preventDefault();
    const viewer_name = dom.viewerNameInput.value.trim() || 'Minh Anh';
    const comment = dom.commentInput.value.trim();

    if (!comment) {
      dom.commentInput.focus();
      return;
    }

    if (!hasSessionId()) {
      showAlert(
        'warn',
        'Chưa kết nối WebRTC',
        'Vui lòng bấm "Kết nối WebRTC" để nhận sessionid trước khi gửi bình luận mô phỏng.'
      );
      return;
    }

    dom.sendCommentBtn.disabled = true;
    dom.sendCommentBtn.textContent = 'AI đang trả lời...';

    try {
      const res = await apiJson('/api/comment', {
        method: 'POST',
        body: JSON.stringify({
          sessionid: state.sessionId,
          viewer_name,
          comment,
          interrupt: Boolean(dom.commentInterruptCheck.checked),
        }),
      });

      if (typeof res.llm_ms === 'number' && Number.isFinite(res.llm_ms)) {
        dom.metricLlmMs.textContent = `${Math.round(res.llm_ms)} ms`;
      }

      appendChatTurn({
        viewerName: res.viewer_name || viewer_name,
        comment: res.comment || comment,
        replyText: res.reply_text || '',
        llmMs: res.llm_ms,
        ttsMs: res.tts_ms,
        totalMs: res.total_ms,
      });

      dom.commentInput.value = '';
      dom.commentInput.focus();
    } catch (err) {
      showAlert('error', 'Xử lý bình luận (Mode 2) thất bại', err.message);
    } finally {
      dom.sendCommentBtn.disabled = false;
      dom.sendCommentBtn.textContent = 'Gửi Comment';
    }
  }

  // === Event Binding ===
  function bindEvents() {
    dom.tunnelForm.addEventListener('submit', handleSaveTunnel);
    dom.connectBtn.addEventListener('click', handleToggleWebRTC);
    dom.dismissAlertBtn.addEventListener('click', hideAlert);

    dom.interruptBtn.addEventListener('click', handleInterrupt);
    dom.muteBtn.addEventListener('click', handleToggleMute);

    dom.tabMode1.addEventListener('click', () => activateTab(1));
    dom.tabMode2.addEventListener('click', () => activateTab(2));

    dom.scriptInput.addEventListener('input', updateWordCount);
    dom.scriptInput.addEventListener('keydown', (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        dom.scriptForm.requestSubmit();
      }
    });
    dom.scriptForm.addEventListener('submit', handleSpeakSubmit);

    dom.scriptSampleBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        dom.scriptInput.value = btn.dataset.sample || '';
        updateWordCount();
        dom.scriptInput.focus();
      });
    });

    dom.commentForm.addEventListener('submit', handleCommentSubmit);
    dom.commentSampleBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        dom.commentInput.value = btn.dataset.sample || '';
        dom.commentInput.focus();
      });
    });

    dom.clearLogBtn.addEventListener('click', clearChatLog);
    window.addEventListener('beforeunload', () => disconnectWebRTC(true));
  }

  // === Init ===
  async function init() {
    bindEvents();
    updateMuteButton();
    updateWordCount();
    setWebRTCState('idle');
    await loadConfig();
    await refreshStatus();
  }

  init();
})();
