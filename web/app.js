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
    prevVideoBytes: null,
    prevVideoBytesTimestamp: null,
    motionEnabled: false,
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
    avatarAudio: document.getElementById('avatarAudio'),
    videoPlaceholder: document.getElementById('videoPlaceholder'),
    aiDisclosureBadge: document.getElementById('aiDisclosureBadge'),
    aiDisclosureToggle: document.getElementById('aiDisclosureToggle'),
    interruptBtn: document.getElementById('interruptBtn'),
    muteBtn: document.getElementById('muteBtn'),
    sessionIdReadout: document.getElementById('sessionIdReadout'),

    tiktokForm: document.getElementById('tiktokForm'),
    tiktokUsernameInput: document.getElementById('tiktokUsernameInput'),
    tiktokConnectBtn: document.getElementById('tiktokConnectBtn'),
    tiktokDisconnectBtn: document.getElementById('tiktokDisconnectBtn'),
    tiktokStatusPill: document.getElementById('tiktokStatusPill'),
    tiktokStatusText: document.getElementById('tiktokStatusText'),
    tiktokFeedback: document.getElementById('tiktokFeedback'),

    activeGestureReadout: document.getElementById('activeGestureReadout'),
    activeEmotionReadout: document.getElementById('activeEmotionReadout'),
    gestureBtns: document.querySelectorAll('.gesture-btn'),
    gestureFeedback: document.getElementById('gestureFeedback'),

    motionStatusPill: document.getElementById('motionStatusPill'),
    motionStatusText: document.getElementById('motionStatusText'),
    motionToggleBtn: document.getElementById('motionToggleBtn'),
    motionClipReadout: document.getElementById('motionClipReadout'),
    motionTransitionReadout: document.getElementById('motionTransitionReadout'),
    motionSwitchesReadout: document.getElementById('motionSwitchesReadout'),
    motionFeedback: document.getElementById('motionFeedback'),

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
    const isMuted = Boolean(dom.avatarAudio ? dom.avatarAudio.muted : dom.avatarVideo.muted);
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
    state.prevVideoBytes = null;
    state.prevVideoBytesTimestamp = null;
    dom.metricFps.textContent = '--';
    dom.metricFps.title = '';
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
        let bitrateKbps = null;
        let frameWidth = null;
        let frameHeight = null;
        let framesDropped = null;
        let packetsLost = null;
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

            if (typeof report.bytesReceived === 'number') {
              if (state.prevVideoBytes !== null && state.prevVideoBytesTimestamp !== null) {
                const dtBytes = (report.timestamp - state.prevVideoBytesTimestamp) / 1000;
                if (dtBytes > 0) {
                  bitrateKbps = ((report.bytesReceived - state.prevVideoBytes) * 8) / (dtBytes * 1000);
                }
              }
              state.prevVideoBytes = report.bytesReceived;
              state.prevVideoBytesTimestamp = report.timestamp;
            }

            if (typeof report.frameWidth === 'number' && typeof report.frameHeight === 'number') {
              frameWidth = report.frameWidth;
              frameHeight = report.frameHeight;
            }
            if (typeof report.framesDropped === 'number') {
              framesDropped = report.framesDropped;
            }
            if (typeof report.packetsLost === 'number') {
              packetsLost = report.packetsLost;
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
          const fpsRounded = Math.round(fps);
          const brLabel =
            bitrateKbps !== null && Number.isFinite(bitrateKbps)
              ? ` · ${(bitrateKbps / 1000).toFixed(1)}M`
              : '';
          dom.metricFps.textContent = `${fpsRounded}${brLabel}`;

          const resLabel = frameWidth && frameHeight ? `${frameWidth}x${frameHeight}` : '--';
          const kbpsLabel =
            bitrateKbps !== null && Number.isFinite(bitrateKbps) ? `${Math.round(bitrateKbps)} kbps` : '--';
          const dropLabel = framesDropped !== null ? framesDropped : '--';
          const lossLabel = packetsLost !== null ? packetsLost : '--';
          dom.metricFps.title = `FPS: ${fpsRounded} | Res: ${resLabel} | Bitrate: ${kbpsLabel} | Dropped: ${dropLabel} | Lost: ${lossLabel}`;
          console.debug('[WebRTC video]', {
            fps: fpsRounded,
            resolution: resLabel,
            bitrateKbps: bitrateKbps !== null ? Math.round(bitrateKbps) : null,
            framesDropped,
            packetsLost,
          });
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
    if (dom.avatarAudio) {
      dom.avatarAudio.srcObject = null;
    }
    setSessionId(null);
    setWebRTCState('idle');

    if (!silent) {
      hideAlert();
    }
  }

  async function tryPlayVideo() {
    try {
      await dom.avatarVideo.play();
    } catch (_) {
      // Video play may require muted fallback
      if (!dom.avatarVideo.muted) {
        dom.avatarVideo.muted = true;
        try {
          await dom.avatarVideo.play();
        } catch (__) {
          // Ignore
        }
      }
    }

    if (dom.avatarAudio && dom.avatarAudio.srcObject) {
      try {
        await dom.avatarAudio.play();
      } catch (_) {
        if (!dom.avatarAudio.muted) {
          dom.avatarAudio.muted = true;
          updateMuteButton();
          showAlert(
            'warn',
            'Trình duyệt đang tạm tắt tiếng tự động',
            'Nhấn nút "Bật tiếng" bên dưới khung video để nghe giọng nói của Avatar.'
          );
        }
      }
    }
  }

  function preferH264Codec(transceiver) {
    try {
      if (!transceiver || typeof transceiver.setCodecPreferences !== 'function') {
        return;
      }
      const caps =
        (typeof RTCRtpReceiver !== 'undefined' && RTCRtpReceiver.getCapabilities
          ? RTCRtpReceiver.getCapabilities('video')
          : null) ||
        (typeof RTCRtpSender !== 'undefined' && RTCRtpSender.getCapabilities
          ? RTCRtpSender.getCapabilities('video')
          : null);
      if (!caps || !Array.isArray(caps.codecs) || caps.codecs.length === 0) {
        return;
      }
      const h264 = caps.codecs.filter((c) => c.mimeType && c.mimeType.toLowerCase() === 'video/h264');
      if (h264.length === 0) {
        return;
      }
      const others = caps.codecs.filter((c) => !c.mimeType || c.mimeType.toLowerCase() !== 'video/h264');
      transceiver.setCodecPreferences([...h264, ...others]);
    } catch (_) {
      // Safe fallback when browser restricts setCodecPreferences
    }
  }

  function mungeVideoBitrateSdp(
    sdp,
    { asKbps = 3000, minKbps = 1500, startKbps = 2500, maxKbps = 4000 } = {}
  ) {
    if (!sdp || typeof sdp !== 'string') {
      return sdp;
    }
    const lineEnding = sdp.includes('\r\n') ? '\r\n' : '\n';
    const lines = sdp.split(/\r?\n/);
    const out = [];
    let inVideo = false;
    let addedBandwidth = false;
    const bitrateParams = `x-google-min-bitrate=${minKbps};x-google-start-bitrate=${startKbps};x-google-max-bitrate=${maxKbps}`;

    for (let i = 0; i < lines.length; i += 1) {
      let line = lines[i];
      if (line.startsWith('m=video')) {
        inVideo = true;
        addedBandwidth = false;
        out.push(line);
        continue;
      }
      if (line.startsWith('m=')) {
        inVideo = false;
        out.push(line);
        continue;
      }

      if (inVideo) {
        if (line.startsWith('b=AS:')) {
          out.push(`b=AS:${asKbps}`);
          addedBandwidth = true;
          continue;
        }
        if (line.startsWith('c=') && !addedBandwidth) {
          out.push(line);
          out.push(`b=AS:${asKbps}`);
          addedBandwidth = true;
          continue;
        }
        if (line.startsWith('a=fmtp:') && !line.includes('x-google-min-bitrate')) {
          line = `${line};${bitrateParams}`;
        }
      }
      out.push(line);
    }
    return out.join(lineEnding);
  }

  async function connectWebRTC() {
    hideAlert();
    disconnectWebRTC(true);
    dom.avatarVideo.muted = false;
    if (dom.avatarAudio) {
      dom.avatarAudio.muted = false;
      dom.avatarAudio.volume = 1.0;
    }
    updateMuteButton();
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

      const videoTransceiver = pc.addTransceiver('video', { direction: 'recvonly' });
      preferH264Codec(videoTransceiver);
      pc.addTransceiver('audio', { direction: 'recvonly' });

      pc.ontrack = (event) => {
        if (event.track.kind === 'audio' && dom.avatarAudio) {
          const audioStream =
            event.streams && event.streams[0] ? event.streams[0] : new MediaStream([event.track]);
          dom.avatarAudio.srcObject = audioStream;
          dom.avatarAudio.muted = false;
          dom.avatarAudio.volume = 1.0;
          updateMuteButton();
          dom.avatarAudio.play().catch(() => {
            dom.avatarAudio.muted = true;
            updateMuteButton();
            showAlert(
              'warn',
              'Trình duyệt đang tạm tắt tiếng tự động',
              'Nhấn nút "Bật tiếng" bên dưới khung video để nghe giọng nói của Avatar.'
            );
          });
        } else {
          if (!state.remoteStream.getTracks().some((t) => t.id === event.track.id)) {
            state.remoteStream.addTrack(event.track);
          }
          if (dom.avatarVideo.srcObject !== state.remoteStream) {
            dom.avatarVideo.srcObject = state.remoteStream;
          }
          dom.videoPlaceholder.hidden = true;
          tryPlayVideo();
        }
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
      const mungedOfferSdp = mungeVideoBitrateSdp(localDesc.sdp);
      const answer = await apiJson('/api/webrtc/offer', {
        method: 'POST',
        body: JSON.stringify({
          sdp: mungedOfferSdp,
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
        sdp: mungeVideoBitrateSdp(answer.sdp),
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
    const nextMuted = !(dom.avatarAudio ? dom.avatarAudio.muted : dom.avatarVideo.muted);
    dom.avatarVideo.muted = nextMuted;
    if (dom.avatarAudio) {
      dom.avatarAudio.muted = nextMuted;
      if (!nextMuted && dom.avatarAudio.srcObject) {
        dom.avatarAudio.volume = 1.0;
        dom.avatarAudio.play().catch(() => {});
      }
    }
    updateMuteButton();
    if (!nextMuted && dom.avatarVideo.srcObject) {
      dom.avatarVideo.play().catch(() => {});
    }
  }

  function updateAiDisclosureBadge() {
    if (!dom.aiDisclosureBadge || !dom.aiDisclosureToggle) return;
    dom.aiDisclosureBadge.hidden = !dom.aiDisclosureToggle.checked;
  }

  // === TikTok LIVE Connection ===
  function setTikTokStatusUI(data) {
    const connected = Boolean(data && (data.connected || data.status === 'connected' || data.is_connected));
    const connecting = Boolean(data && data.status === 'connecting');
    const uniqueId = (data && (data.unique_id || data.username)) || '';

    if (connected) {
      dom.tiktokStatusPill.dataset.state = 'connected';
      dom.tiktokStatusText.textContent = uniqueId ? `TikTok: @${uniqueId}` : 'TikTok: Đã kết nối';
    } else if (connecting) {
      dom.tiktokStatusPill.dataset.state = 'connecting';
      dom.tiktokStatusText.textContent = 'TikTok: Đang kết nối...';
    } else {
      dom.tiktokStatusPill.dataset.state = 'offline';
      dom.tiktokStatusText.textContent = 'TikTok: Chưa kết nối';
    }

    dom.tiktokConnectBtn.disabled = connected || connecting;
    dom.tiktokDisconnectBtn.disabled = !connected && !connecting;

    if (uniqueId && !dom.tiktokUsernameInput.value.trim()) {
      dom.tiktokUsernameInput.value = uniqueId;
    }
  }

  async function refreshTikTokStatus(silent = true) {
    try {
      const status = await apiJson('/api/tiktok/status', { method: 'GET' });
      setTikTokStatusUI(status);
      return status;
    } catch (err) {
      setTikTokStatusUI({ connected: false });
      if (!silent) {
        dom.tiktokFeedback.dataset.state = 'error';
        dom.tiktokFeedback.textContent = `Không thể kiểm tra trạng thái TikTok: ${err.message}`;
      }
      return null;
    }
  }

  async function handleTikTokConnect(event) {
    event.preventDefault();
    const raw = dom.tiktokUsernameInput.value.trim();
    const unique_id = raw.replace(/^@+/, '');

    if (!unique_id) {
      dom.tiktokFeedback.dataset.state = 'error';
      dom.tiktokFeedback.textContent = 'Vui lòng nhập @username kênh TikTok LIVE.';
      dom.tiktokUsernameInput.focus();
      return;
    }

    setTikTokStatusUI({ status: 'connecting', unique_id });
    dom.tiktokFeedback.dataset.state = '';
    dom.tiktokFeedback.textContent = `Đang kết nối tới TikTok LIVE @${unique_id}...`;

    try {
      const res = await apiJson('/api/tiktok/connect', {
        method: 'POST',
        body: JSON.stringify({ unique_id }),
      });
      setTikTokStatusUI(res && typeof res === 'object' ? { connected: true, unique_id, ...res } : { connected: true, unique_id });
      dom.tiktokFeedback.dataset.state = 'ok';
      dom.tiktokFeedback.textContent = `Đã kết nối TikTok LIVE @${unique_id}.`;
    } catch (err) {
      setTikTokStatusUI({ connected: false });
      dom.tiktokFeedback.dataset.state = 'error';
      dom.tiktokFeedback.textContent = `Kết nối TikTok thất bại: ${err.message}`;
      showAlert('error', 'Không thể kết nối TikTok LIVE', err.message);
    }
  }

  async function handleTikTokDisconnect() {
    dom.tiktokDisconnectBtn.disabled = true;
    dom.tiktokFeedback.dataset.state = '';
    dom.tiktokFeedback.textContent = 'Đang ngắt kết nối TikTok LIVE...';

    try {
      const res = await apiJson('/api/tiktok/disconnect', {
        method: 'POST',
      });
      setTikTokStatusUI(res && typeof res === 'object' ? { connected: false, ...res } : { connected: false });
      dom.tiktokFeedback.dataset.state = 'ok';
      dom.tiktokFeedback.textContent = 'Đã ngắt kết nối TikTok LIVE.';
    } catch (err) {
      dom.tiktokFeedback.dataset.state = 'error';
      dom.tiktokFeedback.textContent = `Ngắt kết nối thất bại: ${err.message}`;
      showAlert('error', 'Ngắt kết nối TikTok LIVE thất bại', err.message);
      await refreshTikTokStatus(true);
    }
  }

  // === Gesture / Action Controls ===
  function updateGestureDisplay(gestureId, emotion) {
    if (gestureId) {
      dom.activeGestureReadout.textContent = String(gestureId);
      dom.gestureBtns.forEach((btn) => {
        btn.classList.toggle('is-active', btn.dataset.gesture === String(gestureId));
      });
    }
    if (emotion !== undefined && emotion !== null && emotion !== '') {
      dom.activeEmotionReadout.textContent = String(emotion);
    }
  }

  async function handleTriggerGesture(gestureId, triggerBtn) {
    if (!gestureId) return;
    if (triggerBtn) {
      triggerBtn.disabled = true;
    }
    dom.gestureFeedback.dataset.state = '';
    dom.gestureFeedback.textContent = `Đang gửi cử chỉ "${gestureId}"...`;

    try {
      const body = { gesture_id: gestureId };
      if (hasSessionId()) {
        body.sessionid = state.sessionId;
      }
      const res = await apiJson('/api/gesture', {
        method: 'POST',
        body: JSON.stringify(body),
      });
      if (!res || res.triggered === false) {
        const reason =
          (res && res.reason) ||
          'LiveTalking chưa bật --customvideo_config hoặc chưa có session';
        dom.gestureFeedback.dataset.state = 'error';
        dom.gestureFeedback.textContent = `Chưa kích hoạt được cử chỉ "${gestureId}": ${reason}`;
        return;
      }
      const activeGesture = res.gesture_id || gestureId;
      const activeEmotion = res.emotion ? res.emotion : undefined;
      updateGestureDisplay(activeGesture, activeEmotion);
      dom.gestureFeedback.dataset.state = 'ok';
      dom.gestureFeedback.textContent = `Đã kích hoạt cử chỉ "${activeGesture}".`;
    } catch (err) {
      dom.gestureFeedback.dataset.state = 'error';
      dom.gestureFeedback.textContent = `Lỗi kích hoạt cử chỉ: ${err.message}`;
    } finally {
      if (triggerBtn) {
        triggerBtn.disabled = false;
      }
    }
  }

  // === Anti-Loop Motion Controls ===
  function setMotionStatusUI(data) {
    const enabled = Boolean(data && data.enabled);
    state.motionEnabled = enabled;

    dom.motionStatusPill.dataset.state = enabled ? 'online' : 'offline';
    dom.motionStatusText.textContent = enabled ? 'Motion: Đang bật' : 'Motion: Đang tắt';
    dom.motionToggleBtn.textContent = enabled ? 'Tắt Anti-Loop' : 'Bật Anti-Loop';
    dom.motionToggleBtn.classList.toggle('btn-danger', enabled);
    dom.motionToggleBtn.classList.toggle('btn-secondary', !enabled);

    const clipVal =
      data && data.last_audiotype !== undefined && data.last_audiotype !== null
        ? `#${data.last_audiotype}${data.last_gesture ? ` (${data.last_gesture})` : ''}`
        : '--';
    dom.motionClipReadout.textContent = clipVal;

    const tMode = (data && data.transition_mode) || '';
    const tFrames = data && typeof data.transition_frames === 'number' ? data.transition_frames : null;
    dom.motionTransitionReadout.textContent = tMode
      ? `${tMode}${tFrames !== null ? ` · ${tFrames}f` : ''}`
      : '--';

    const switches = data && typeof data.idle_switches === 'number' ? data.idle_switches : 0;
    dom.motionSwitchesReadout.textContent = String(switches);
  }

  async function refreshMotionStatus(silent = true) {
    try {
      const status = await apiJson('/api/motion/status', { method: 'GET' });
      setMotionStatusUI(status);
      return status;
    } catch (err) {
      if (!silent) {
        dom.motionFeedback.dataset.state = 'error';
        dom.motionFeedback.textContent = `Không thể lấy trạng thái Anti-Loop Motion: ${err.message}`;
      }
      return null;
    }
  }

  async function handleToggleMotion() {
    const nextEnabled = !state.motionEnabled;
    dom.motionToggleBtn.disabled = true;
    dom.motionFeedback.dataset.state = '';
    dom.motionFeedback.textContent = nextEnabled
      ? 'Đang bật Anti-Loop Motion...'
      : 'Đang tắt Anti-Loop Motion...';

    try {
      const res = await apiJson('/api/motion/toggle', {
        method: 'POST',
        body: JSON.stringify({ enabled: nextEnabled }),
      });
      setMotionStatusUI(
        res && typeof res === 'object' ? { enabled: nextEnabled, ...res } : { enabled: nextEnabled }
      );
      dom.motionFeedback.dataset.state = 'ok';
      dom.motionFeedback.textContent = nextEnabled
        ? 'Đã bật Anti-Loop Motion.'
        : 'Đã tắt Anti-Loop Motion.';
    } catch (err) {
      dom.motionFeedback.dataset.state = 'error';
      dom.motionFeedback.textContent = `Lỗi đổi trạng thái Anti-Loop Motion: ${err.message}`;
      showAlert('error', 'Không thể đổi trạng thái Anti-Loop Motion', err.message);
    } finally {
      dom.motionToggleBtn.disabled = false;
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
  function appendChatTurn({ viewerName, comment, replyText, llmMs, ttsMs, totalMs, gestureId, emotion }) {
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

    if (gestureId) {
      const gestureBadge = document.createElement('span');
      gestureBadge.className = 'latency-badge';
      gestureBadge.textContent = `Gesture: ${gestureId}`;
      badgesRow.appendChild(gestureBadge);
    }

    if (emotion) {
      const emotionBadge = document.createElement('span');
      emotionBadge.className = 'latency-badge';
      emotionBadge.textContent = `Emotion: ${emotion}`;
      badgesRow.appendChild(emotionBadge);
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

      if (res.gesture_id || res.emotion) {
        updateGestureDisplay(res.gesture_id, res.emotion);
      }

      appendChatTurn({
        viewerName: res.viewer_name || viewer_name,
        comment: res.comment || comment,
        replyText: res.reply_text || '',
        llmMs: res.llm_ms,
        ttsMs: res.tts_ms,
        totalMs: res.total_ms,
        gestureId: res.gesture_id,
        emotion: res.emotion,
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
    dom.aiDisclosureToggle.addEventListener('change', updateAiDisclosureBadge);

    dom.tiktokForm.addEventListener('submit', handleTikTokConnect);
    dom.tiktokDisconnectBtn.addEventListener('click', handleTikTokDisconnect);

    dom.gestureBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        handleTriggerGesture(btn.dataset.gesture, btn);
      });
    });

    dom.motionToggleBtn.addEventListener('click', handleToggleMotion);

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
    updateAiDisclosureBadge();
    updateWordCount();
    setWebRTCState('idle');
    await loadConfig();
    await refreshStatus();
    await refreshTikTokStatus(true);
    await refreshMotionStatus(true);
  }

  init();
})();
