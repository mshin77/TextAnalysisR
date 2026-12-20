function googleTranslateElementInit() {
    try {
        if (typeof google !== 'undefined' &&
            google.translate &&
            typeof google.translate.TranslateElement === 'function') {
            new google.translate.TranslateElement({
                pageLanguage: "en",
                includedLanguages: "af,sq,am,ar,hy,az,eu,be,bn,bs,bg,ca,ceb,zh-CN,zh-TW,co,hr,cs,da,nl,en,eo,et,fil,fi,fr,fy,gl,ka,de,el,gu,ht,ha,haw,iw,hi,hmn,hu,is,ig,id,ga,it,ja,jw,kn,kk,km,rw,ko,ku,ky,lo,la,lv,lt,lb,mk,mg,ms,ml,mt,mi,mr,mn,my,ne,no,ps,fa,pl,pt,pa,ro,ru,sm,gd,sr,st,sn,sd,si,sk,sl,so,es,su,sw,sv,tg,ta,tt,te,th,tr,tk,uk,ur,ug,uz,vi,cy,xh,yi,yo,zu"
            }, "google_translate_element");
        }
    } catch (e) {
        console.log("Google Translate initialization skipped:", e.message);
    }
}

window.toggleTranslate = function(force) {
    var dropdown = document.getElementById('translate_dropdown');
    if (!dropdown) return;

    var open = typeof force === 'boolean' ? force : !dropdown.classList.contains('show');
    dropdown.classList.toggle('show', open);
    dropdown.style.display = open ? 'block' : 'none';
    $('#translate_icon').attr('aria-expanded', open ? 'true' : 'false');
}

$(document).on('keydown', function(e) {
    var dropdown = document.getElementById('translate_dropdown');
    if (e.key !== 'Escape' || !dropdown || !dropdown.classList.contains('show')) return;
    window.toggleTranslate();
    $('#translate_icon').trigger('focus');
});

// Trigger Google Translate by selecting language in native dropdown
window.selectGoogleTranslateLanguage = function(langCode) {
    var combo = document.querySelector('.goog-te-combo');
    if (combo) {
        combo.value = langCode;
        combo.dispatchEvent(new Event('change'));
    }
}

var ttsState = {
    synth: window.speechSynthesis,
    utterance: null,
    isActive: false,
    isPaused: false,
    voices: [],
    blocks: null,
    blockIndex: 0,
    lang: 'en',
    voice: null,
    charBudget: 5000
};

function loadVoices() {
    ttsState.voices = ttsState.synth.getVoices();
    if (ttsState.voices.length === 0) {
        ttsState.synth.addEventListener('voiceschanged', function() {
            ttsState.voices = ttsState.synth.getVoices();
        });
    }
}

function detectCurrentLanguage() {
    var translateElement = document.getElementById('google_translate_element');
    if (translateElement) {
        var select = translateElement.querySelector('select');
        if (select && select.value) {
            return select.value;
        }
    }
    return 'en';
}

function selectBestVoice(language) {
    if (ttsState.voices.length === 0) {
        loadVoices();
        return null;
    }

    var langCode = language.split('-')[0];
    var availableVoices = ttsState.voices.filter(function(voice) {
        return voice.lang.toLowerCase().startsWith(langCode.toLowerCase());
    });

    if (availableVoices.length === 0) {
        availableVoices = ttsState.voices.filter(function(voice) {
            return voice.lang.toLowerCase().startsWith('en');
        });
    }

    if (availableVoices.length === 0) {
        return null;
    }

    var femaleVoices = [];
    var maleVoices = [];

    availableVoices.forEach(function(voice) {
        var name = voice.name.toLowerCase();
        var uri = (voice.voiceURI || '').toLowerCase();
        var combined = name + ' ' + uri;

        var femalePatterns = /female|woman|zira|hazel|susan|linda|heather|samantha|victoria|karen|moira|fiona|amélie|audrey|marie|monica|paulina|carmit|kyoko|sin-ji|ting-ting|ya-ling|yuna/i;
        var malePatterns = /\b(male|man|david|mark|richard|alex|daniel|thomas|fred|oliver|diego|jorge|juan|nicolas|otoya|luca|xander|henrik)\b/i;

        if (combined.match(femalePatterns)) {
            femaleVoices.push(voice);
        } else if (combined.match(malePatterns) && !combined.match(/female/i)) {
            maleVoices.push(voice);
        }
    });

    if (femaleVoices.length > 0) {
        return femaleVoices[0];
    }

    if (maleVoices.length > 0) {
        return maleVoices[0];
    }

    return availableVoices[0];
}

window.toggleTTS = function() {
    if (!ttsState.synth) {
        alert('Text-to-speech is not supported in your browser. Please use Chrome, Firefox, Safari, or Edge.');
        return;
    }

    if (ttsState.isActive) {
        stopTTS();
    } else {
        startTTS();
    }
}

function collectReadableBlocks() {
    var container = document.getElementById('main-content');
    if (!container) return [];
    var sel = 'p,h1,h2,h3,h4,h5,h6,li,blockquote,td,dd,dt,figcaption';
    var excl = 'nav,.navbar,.nav,.nav-pills,[role="tablist"],[role="navigation"],script,style,[aria-hidden="true"]';
    return Array.prototype.slice.call(container.querySelectorAll(sel)).filter(function(el) {
        if (el.closest(excl)) return false;
        if (el.querySelector(sel)) return false;
        if ((el.innerText || '').trim().length < 2) return false;
        var cs = getComputedStyle(el);
        if (cs.display === 'none' || cs.visibility === 'hidden') return false;
        if (el.offsetParent === null) return false;
        return true;
    });
}

function clearTTSHighlight() {
    var el = document.querySelector('.tts-reading');
    if (el) el.classList.remove('tts-reading');
}

function speakPlain(text, lang, voice) {
    var u = new SpeechSynthesisUtterance(text);
    u.lang = lang;
    if (voice) u.voice = voice;
    u.onstart = function() { ttsState.isActive = true; ttsState.isPaused = false; updateTTSIcon(); };
    u.onend = function() { ttsState.isActive = false; ttsState.isPaused = false; updateTTSIcon(); };
    u.onerror = function() { ttsState.isActive = false; ttsState.isPaused = false; updateTTSIcon(); };
    ttsState.blocks = null;
    ttsState.utterance = u;
    ttsState.synth.speak(u);
}

function speakNextBlock() {
    clearTTSHighlight();
    if (!ttsState.isActive || !ttsState.blocks || ttsState.blockIndex >= ttsState.blocks.length) {
        ttsState.isActive = false;
        ttsState.isPaused = false;
        updateTTSIcon();
        return;
    }
    var el = ttsState.blocks[ttsState.blockIndex];
    var text = (el.innerText || '').trim();
    if (!text || ttsState.charBudget <= 0) {
        ttsState.blockIndex++;
        speakNextBlock();
        return;
    }
    if (text.length > ttsState.charBudget) text = text.substring(0, ttsState.charBudget);
    ttsState.charBudget -= text.length;

    var u = new SpeechSynthesisUtterance(text);
    u.lang = ttsState.lang;
    if (ttsState.voice) u.voice = ttsState.voice;
    u.onstart = function() {
        el.classList.add('tts-reading');
        try { el.scrollIntoView({ behavior: 'smooth', block: 'center' }); } catch (e) { el.scrollIntoView(); }
    };
    u.onend = function() {
        el.classList.remove('tts-reading');
        ttsState.blockIndex++;
        speakNextBlock();
    };
    u.onerror = function() {
        el.classList.remove('tts-reading');
        ttsState.blockIndex++;
        speakNextBlock();
    };
    ttsState.utterance = u;
    ttsState.synth.speak(u);
}

function startTTS() {
    if (ttsState.synth.speaking) {
        ttsState.synth.cancel();
    }

    loadVoices();
    clearTTSHighlight();

    var lang = detectCurrentLanguage();
    var voice = selectBestVoice(lang);

    // an explicit text selection is read as-is (the browser already highlights it)
    var selText = (window.getSelection && window.getSelection().toString())
        ? window.getSelection().toString().trim() : '';
    if (selText) {
        speakPlain(selText.substring(0, 5000), lang, voice);
        return;
    }

    // read-along: one utterance per content block, highlighting the current block
    var blocks = collectReadableBlocks();
    if (blocks.length === 0) {
        var mc = document.getElementById('main-content');
        var txt = mc ? (mc.innerText || '').trim() : '';
        if (!txt) { alert('No text found to read.'); return; }
        speakPlain(txt.substring(0, 5000), lang, voice);
        return;
    }

    ttsState.blocks = blocks;
    ttsState.blockIndex = 0;
    ttsState.lang = lang;
    ttsState.voice = voice;
    ttsState.charBudget = 5000;
    ttsState.isActive = true;
    ttsState.isPaused = false;
    updateTTSIcon();
    speakNextBlock();
}

function pauseTTS() {
    if (ttsState.synth && ttsState.isActive) {
        if (ttsState.isPaused) {
            ttsState.synth.resume();
            ttsState.isPaused = false;
            announceToScreenReader('Text to speech resumed');
        } else {
            ttsState.synth.pause();
            ttsState.isPaused = true;
            announceToScreenReader('Text to speech paused');
        }
        updateTTSIcon();
    }
}

function stopTTS() {
    if (ttsState.synth) {
        ttsState.isActive = false;
        ttsState.isPaused = false;
        ttsState.blocks = null;
        ttsState.blockIndex = 0;
        ttsState.synth.cancel();
        clearTTSHighlight();
        updateTTSIcon();
        announceToScreenReader('Text to speech stopped');
    }
}

function updateTTSIcon() {
    var ttsToggle = document.getElementById('tts_toggle');
    var ttsIcon = document.getElementById('tts_icon');

    if (!ttsToggle || !ttsIcon) return;

    if (ttsState.isActive) {
        ttsToggle.classList.add('tts-active');
        if (ttsState.isPaused) {
            ttsIcon.className = 'fa fa-pause';
            ttsToggle.title = 'Resume';
        } else {
            ttsIcon.className = 'fa fa-volume-up';
            ttsToggle.title = 'Stop reading';
        }
    } else {
        ttsToggle.classList.remove('tts-active');
        ttsIcon.className = 'fa fa-volume-up';
        ttsToggle.title = 'Read aloud';
    }
}

function announceToScreenReader(message) {
    var ariaRegion = document.getElementById('accessible-notifications');
    if (ariaRegion) {
        ariaRegion.textContent = message;
    }
}

document.addEventListener('keydown', function(e) {
    if (e.altKey && e.key === 's') {
        e.preventDefault();
        toggleTTS();
    }
    if (e.altKey && e.key === 'p') {
        e.preventDefault();
        pauseTTS();
    }
    if (e.key === 'Escape' && ttsState.isActive) {
        e.preventDefault();
        stopTTS();
    }
});

$(document).on('keydown', '#entity_table input[type="text"]', function(e) {
    if (e.key === 'Enter' || e.keyCode === 13) {
        e.preventDefault();
        $(this).blur();
    }
});

$(document).on('dblclick', '#entity_table td:last-child .entity-badge', function(e) {
    e.stopPropagation();
    var $td = $(this).closest('td');
    $td.trigger('dblclick');
});

// Entity color editing - click on entity badge to edit color
$(document).on('click', '#entity_table .entity-badge', function(e) {
    e.stopPropagation();
    var entityName = $(this).data('entity');
    var lemmaName = $(this).data('lemma');
    if (entityName) {
        var bgColor = $(this).css('background-color');
        var hex = '#757575';
        if (bgColor && bgColor.indexOf('rgb') === 0) {
            var parts = bgColor.match(/\d+/g);
            if (parts && parts.length >= 3) {
                hex = '#' +
                    ('0' + parseInt(parts[0]).toString(16)).slice(-2) +
                    ('0' + parseInt(parts[1]).toString(16)).slice(-2) +
                    ('0' + parseInt(parts[2]).toString(16)).slice(-2);
            }
        } else if (bgColor && bgColor.charAt(0) === '#') {
            hex = bgColor;
        }
        Shiny.setInputValue('edit_entity_color', {
            entity: entityName,
            lemma: lemmaName || '',
            color: hex,
            time: new Date().getTime()
        }, {priority: 'event'});
    }
});

// native titles cannot be repositioned and clip at the right edge, so header controls use data-tip
$(document).ready(function() {
    var moveTitle = function(el) {
        var title = el.getAttribute('title');
        if (!title) return;
        el.setAttribute('data-tip', title);
        el.removeAttribute('title');
    };
    var controls = document.querySelector('.top-right-controls');
    if (controls) {
        controls.querySelectorAll('a[title]').forEach(moveTitle);
        new MutationObserver(function(mutations) {
            mutations.forEach(function(m) { moveTitle(m.target); });
        }).observe(controls, { subtree: true, attributes: true, attributeFilter: ['title'] });
    }
    $(document).on('shiny:value', function() {
        setTimeout(function() {
            document.querySelectorAll('.qc-project-actions > [title]').forEach(moveTitle);
        }, 0);
    });
});

$(document).ready(function() {
    function fixTooltipWrapping() {
        $('.hoverlayer .hovertext').each(function() {
            var $this = $(this);
            var $rect = $this.find('rect');
            var $text = $this.find('text');

            $text.attr('text-anchor', 'start');
            $text.css('text-align', 'left');

            var textWidth = $text[0] ? $text[0].getBBox().width : 0;
            if (textWidth > 400) {
                $rect.attr('width', 450);
                $text.find('tspan').each(function() {
                    var tspan = $(this);
                    var text = tspan.text();
                    if (text.length > 60) {
                        tspan.attr('style', 'word-wrap: break-word; white-space: pre-wrap;');
                    }
                });
            }
        });
    }

    // each re-render purges plotly listeners, so the hover handler is bound again on every value
    var wrapOnHover = function() { window.requestAnimationFrame(fixTooltipWrapping); };
    $(document).on('shiny:value', function(event) {
        setTimeout(function() {
            var el = document.getElementById(event.name);
            if (!el || !el.on) return;
            if (el.removeListener) el.removeListener('plotly_hover', wrapOnHover);
            el.on('plotly_hover', wrapOnHover);
        }, 0);
    });

    if (!$('#accessible-notifications').length) {
        $('body').append('<div id="accessible-notifications" class="sr-only" role="status" aria-live="polite" aria-atomic="true"></div>');
    }
    if (!$('#visual-notifications').length) {
        $('body').append('<div id="visual-notifications" class="notification-container" role="region" aria-label="Notifications"></div>');
    }

    var observer = new MutationObserver(function(mutations) {
        mutations.forEach(function(mutation) {
            if (mutation.type === 'childList') {
                mutation.addedNodes.forEach(function(node) {
                    if (node.nodeType === 1) {
                        var ariaLabel = node.getAttribute('aria-label');
                        if (ariaLabel) {
                            var ariaRegion = document.getElementById('accessible-notifications');
                            if (ariaRegion) {
                                ariaRegion.textContent = ariaLabel;
                            }
                        }
                    }
                });
            }
        });
    });

    var visualNotifications = document.getElementById('visual-notifications');
    if (visualNotifications) {
        observer.observe(visualNotifications, { childList: true });
    }

    // plotly renders asynchronously after shiny:value, so label after a short delay
    function labelPlotlyOutput(el) {
        var layoutTitle = el.layout && el.layout.title;
        var title = typeof layoutTitle === 'string' ? layoutTitle : (layoutTitle && layoutTitle.text) || '';
        var label = title.replace(/<[^>]+>/g, ' ').trim() || el.id.replace(/_/g, ' ');
        el.setAttribute('role', 'figure');
        el.setAttribute('aria-label', 'Chart: ' + label);
    }
    $(document).on('shiny:value', function(event) {
        var el = event.target;
        if (el && el.classList && el.classList.contains('plotly')) {
            setTimeout(function() { labelPlotlyOutput(el); }, 500);
        }
    });

    function showAppAlert(text) {
        var backdrop = document.createElement('div');
        backdrop.className = 'app-alert-backdrop';
        var dialog = document.createElement('div');
        dialog.className = 'app-alert';
        dialog.setAttribute('role', 'alertdialog');
        dialog.setAttribute('aria-modal', 'true');
        var icon = document.createElement('div');
        icon.className = 'app-alert-icon';
        icon.setAttribute('aria-hidden', 'true');
        var message = text.cloneNode(true);
        message.id = 'app-alert-message';
        dialog.setAttribute('aria-describedby', message.id);
        var actions = document.createElement('div');
        actions.className = 'app-alert-actions';
        var ok = document.createElement('button');
        ok.type = 'button';
        ok.className = 'btn btn-default app-alert-ok';
        ok.textContent = 'Close';
        ok.addEventListener('click', function() { backdrop.remove(); });
        backdrop.addEventListener('keydown', function(e) { if (e.key === 'Escape') backdrop.remove(); });
        actions.appendChild(ok);
        dialog.append(icon, message, actions);
        backdrop.appendChild(dialog);
        document.body.appendChild(backdrop);
        ok.focus();
    }

    function handleShinyNotification(node) {
        var text = node.querySelector('.shiny-notification-content-text');
        if (!text) return;
        if (node.classList.contains('shiny-notification-error')) {
            showAppAlert(text);
            node.remove();
            return;
        }
        var ariaRegion = document.getElementById('accessible-notifications');
        if (ariaRegion) ariaRegion.textContent = text.textContent.trim();
    }
    var shinyNotificationObserver = new MutationObserver(function(mutations) {
        mutations.forEach(function(mutation) {
            mutation.addedNodes.forEach(function(node) {
                if (node.nodeType === 1) setTimeout(function() { handleShinyNotification(node); }, 0);
            });
        });
    });
    new MutationObserver(function() {
        var panel = document.getElementById('shiny-notification-panel');
        if (panel && !panel.dataset.announced) {
            panel.dataset.announced = '1';
            shinyNotificationObserver.observe(panel, { childList: true });
            panel.querySelectorAll('.shiny-notification').forEach(function(node) {
                setTimeout(function() { handleShinyNotification(node); }, 0);
            });
        }
    }).observe(document.body, { childList: true });

    var translateIcon = $('#translate_icon');
    if (translateIcon.length > 0) {
        translateIcon.on('click touchend', function(e) {
            e.preventDefault();
            e.stopPropagation();
            if (typeof window.loadGoogleTranslate === 'function') {
                window.loadGoogleTranslate();
            }
            window.toggleTranslate();
            return false;
        });
    }

    // Close translate dropdown when clicking outside
    $(document).on('click', function(e) {
        var dropdown = document.getElementById('translate_dropdown');
        var icon = document.getElementById('translate_icon');
        if (dropdown && dropdown.classList.contains('show')) {
            if (!dropdown.contains(e.target) && (!icon || !icon.contains(e.target))) {
                window.toggleTranslate(false);
            }
        }
    });

    // Language button click handlers
    $(document).on('click', '.lang-btn', function(e) {
        e.preventDefault();
        e.stopPropagation();
        var lang = $(this).data('lang');
        var dropdown = document.getElementById('translate_dropdown');

        // Trigger Google Translate
        if (typeof selectGoogleTranslateLanguage === 'function') {
            selectGoogleTranslateLanguage(lang);
        }

        // Update active state
        $('.lang-btn').removeClass('active');
        $(this).addClass('active');

        window.toggleTranslate(false);
    });

    var ttsToggle = $('#tts_toggle');
    if (ttsToggle.length > 0) {
        ttsToggle.on('click touchend', function(e) {
            e.preventDefault();
            e.stopPropagation();
            window.toggleTTS();
            return false;
        });
    }

    loadVoices();
    updateTTSIcon();
});

Shiny.addCustomMessageHandler('dismissNotification', function(id) {
    $('#' + id).attr('aria-hidden', 'true').fadeOut(300, function() { $(this).remove(); });
});

// Immediate conditional panel updates for dataset selection
$(document).ready(function() {
  // Remove any delay in conditional panel evaluation
  if (typeof Shiny !== 'undefined') {
    // Force immediate update on dataset_choice change
    $(document).on('change', '#dataset_choice', function() {
      // Trigger immediate conditional panel re-evaluation
      Shiny.shinyapp.$updateConditionals();
    });

    // Also handle selectize events
    $(document).on('change', '.selectize-input', function() {
      Shiny.shinyapp.$updateConditionals();
    });
  }
});

// Browse switches with the dataset choice before the server replies
function syncFileInput() {
  var choice = $('#dataset_choice').val();
  $('#file').prop('disabled', choice !== 'Upload Your File');
}

$(document).on('change', '#dataset_choice', syncFileInput);
$(document).ready(syncFileInput);

// Shiny notification close button handler
$(document).on('shiny:notification', function(event) {
  event.notification.closeButton = true;
});

$(document).on('mouseover', '.shiny-notification', function(e) {
  e.stopPropagation();
});

// Coding mode custom message handler - wait for Shiny to be available
$(document).on('shiny:connected', function() {
  if (typeof Shiny !== 'undefined') {
    Shiny.addCustomMessageHandler('setCodingMode', function(mode) {
      Shiny.setInputValue('coding_mode', mode);
    });
  }
});

// Topic modeling path tab visibility handler
$(document).on('shiny:inputchanged', function(event) {
  if (event.name === 'topic_modeling_path') {
    var path = event.value;
    var tabsToHide = ['8', '9', '10'];
    var activeTab = $('#conditioned3 li.active a');
    if (path === 'embedding' && tabsToHide.includes(activeTab.attr('data-value'))) {
      $('#conditioned3 a').first().tab('show');
    }
    tabsToHide.forEach(function(tabValue) {
      var tabLink = $('#conditioned3 a[data-value="' + tabValue + '"]');
      if (tabLink.length > 0) {
        if (path === 'embedding') {
          tabLink.parent().hide();
        } else {
          tabLink.parent().show();
        }
      }
    });
  }
});

function syncTabSelection() {
  document.querySelectorAll('.nav [data-toggle="tab"]').forEach(function(tab) {
    if (tab.parentElement.classList.contains('active')) tab.setAttribute('aria-current', 'true');
    else tab.removeAttribute('aria-current');
    tab.removeAttribute('aria-expanded');
  });
}

$(function() {
  syncTabSelection();
  $(document).on('shown.bs.tab shiny:bound shiny:value', syncTabSelection);
  var syncPending = false;
  new MutationObserver(function() {
    if (syncPending) return;
    syncPending = true;
    requestAnimationFrame(function() { syncPending = false; syncTabSelection(); });
  }).observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ['class']});

  var modalTrigger = null;
  var lastFocus = null;
  $(document).on('focusin', function(event) {
    if (!event.target.closest('.modal')) lastFocus = event.target;
  });
  $(document).on('show.bs.modal', '.modal', function() {
    modalTrigger = lastFocus;
  });
  $(document).on('hidden.bs.modal', '.modal', function() {
    var trigger = modalTrigger;
    modalTrigger = null;
    if (trigger && trigger.isConnected) trigger.focus();
  });
});

// Dark mode toggle function
function toggleDarkMode() {
  const html = document.documentElement;
  const currentTheme = html.getAttribute('data-theme');
  const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', newTheme);
  localStorage.setItem('theme', newTheme);

  const btn = document.getElementById('dark_mode_toggle');
  if (btn) {
    const icon = btn.querySelector('i');
    if (icon) {
      icon.className = newTheme === 'dark' ? 'fa fa-sun' : 'fa fa-moon';
    }
    btn.setAttribute('aria-label', newTheme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
    btn.title = newTheme === 'dark' ? 'Light mode' : 'Dark mode';
  }
}

// Initialize theme on page load
$(document).ready(function() {
  const savedTheme = localStorage.getItem('theme') || 'light';
  document.documentElement.setAttribute('data-theme', savedTheme);

  const btn = document.getElementById('dark_mode_toggle');
  if (btn) {
    const icon = btn.querySelector('i');
    if (icon) {
      icon.className = savedTheme === 'dark' ? 'fa fa-sun' : 'fa fa-moon';
    }
    btn.setAttribute('aria-label', savedTheme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
    btn.title = savedTheme === 'dark' ? 'Light mode' : 'Dark mode';
  }

  // Initialize Google Translate
  var initAttempts = 0;
  var maxAttempts = 10;

  function tryInitTranslate() {
    initAttempts++;
    var translateElement = document.getElementById('google_translate_element');

    if (!translateElement) {
      if (initAttempts < maxAttempts) {
        setTimeout(tryInitTranslate, 500);
      }
      return;
    }

    if (typeof google !== 'undefined' &&
        google.translate &&
        typeof google.translate.TranslateElement === 'function' &&
        typeof googleTranslateElementInit === 'function') {
      if (translateElement.innerHTML.trim() === '') {
        googleTranslateElementInit();
        setTimeout(function() {
          translateElement.style.display = 'none';
        }, 100);
      } else {
        translateElement.style.display = 'none';
      }
    } else {
      if (initAttempts < maxAttempts) {
        setTimeout(tryInitTranslate, 500);
      }
    }
  }

  setTimeout(tryInitTranslate, 500);

  // Activate first tab by default
  $('#home_nav_menu li:first-child a').tab('show');
});

// Ensure only one option is highlighted at a time in selectize
$(document).ready(function() {
  $(document).on('mouseenter', '.selectize-dropdown .option', function() {
    // Remove active class from all options
    $('.selectize-dropdown .option').removeClass('active');
    // Add active class only to the current hovered option
    $(this).addClass('active');
  });

  $(document).on('mouseleave', '.selectize-dropdown', function() {
    // Clear all active states when mouse leaves dropdown
    $('.selectize-dropdown .option').removeClass('active');
  });

  // WCAG 4.1.2 — set role/aria-modal/aria-labelledby on every Shiny showModal
  $(document).on('shown.bs.modal', '.modal', function () {
    var $m = $(this);
    $m.attr('role', 'dialog').attr('aria-modal', 'true');
    var $title = $m.find('.modal-title').first();
    if ($title.length) {
      var tid = $title.attr('id');
      if (!tid) {
        tid = 'modal-title-' + Math.random().toString(36).slice(2, 9);
        $title.attr('id', tid);
      }
      $m.attr('aria-labelledby', tid);
    }
  });
});



// qualitative coding: device copy, code chips, group reading
(function() {
    var storeKey = 'textanalysisr_qc_project';

    $(document).on('shiny:connected', function() {
        try {
            var saved = window.localStorage.getItem(storeKey);
            if (saved) Shiny.setInputValue('qc_device_copy', JSON.parse(saved));
        } catch (e) {}
    });

    Shiny.addCustomMessageHandler('qcDeviceSave', function(payload) {
        try { window.localStorage.setItem(storeKey, JSON.stringify(payload)); } catch (e) {}
    });
    Shiny.addCustomMessageHandler('qcDeviceClear', function(message) {
        try { window.localStorage.removeItem(storeKey); } catch (e) {}
    });

    var points = function(text) { return Array.from(text).length; };

    var readSelection = function() {
        var box = document.getElementById('qc_ann_text');
        var sel = window.getSelection();
        var range = sel && sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        if (!box || !range || range.collapsed || !box.contains(range.startContainer) || !box.contains(range.endContainer)) return null;
        var before = document.createRange();
        before.selectNodeContents(box);
        before.setEnd(range.startContainer, range.startOffset);
        var start = points(before.toString());
        return { unit: box.getAttribute('data-unit'), start: start, end: start + points(range.toString()) };
    };

    $(document).on('mousedown', '.qc-chip', function(e) { e.preventDefault(); });

    $(document).on('click', '.qc-chip', function() {
        Shiny.setInputValue('qc_ann_apply', { code: this.getAttribute('data-code'), selection: readSelection(), nonce: Date.now() }, { priority: 'event' });
        var sel = window.getSelection();
        if (sel) sel.removeAllRanges();
    });

    $(document).on('click', '.qc-span-chip', function() {
        Shiny.setInputValue('qc_ann_remove', {
            code: this.getAttribute('data-code'),
            start: this.getAttribute('data-start'),
            end: this.getAttribute('data-end')
        }, { priority: 'event' });
    });

    $(document).on('click', '.qc-more', function() {
        Shiny.setInputValue('qc_more', this.getAttribute('data-group'), { priority: 'event' });
    });
})();

(function() {
    // section titles are h5 for styling; expose them at level 2 under the page h1
    function levelHeadings(root) {
        $(root).find('h5:not([aria-level])').attr({ role: 'heading', 'aria-level': '2' });
    }

    function labelTable(table) {
        if (table.getAttribute('aria-label')) return;
        var host = table.closest('.datatables, .shiny-bound-output');
        var name = host && host.id ? host.id.replace(/_/g, ' ') : 'Data';
        table.setAttribute('aria-label', 'Table: ' + name);
    }

    $(document).on('shiny:value', function() {
        setTimeout(function() { levelHeadings(document); }, 300);
    });
    $(document).on('draw.dt', function(event) {
        labelTable(event.target);
    });
    $(document).ready(function() { levelHeadings(document); });
})();

(function () {
  document.addEventListener('click', function (e) {
    var gear = e.target.closest && e.target.closest('#controls_toggle');
    if (!gear) return;
    var tray = gear.parentElement;
    var open = tray.classList.toggle('controls-open');
    gear.setAttribute('aria-expanded', open ? 'true' : 'false');
  });
})();

(function () {
  var pending = false;
  var label = function () {
    pending = false;
    document.querySelectorAll('.input-group > input.form-control[readonly]:not([aria-label])').forEach(function (el) {
      var group = el.closest('.shiny-input-container');
      var title = group && group.querySelector('label.control-label');
      el.setAttribute('aria-label', title && title.textContent.trim() ? title.textContent.trim() : 'Selected file');
    });
  };
  var watch = function () {
    new MutationObserver(function () {
      if (!pending) { pending = true; requestAnimationFrame(label); }
    }).observe(document.body, { childList: true, subtree: true });
    label();
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', watch); else watch();
})();

(function() {
  const overlaps = function(el) {
    const r = $(el).closest('.form-group').find('.irs-grid-text').filter(function() { return $(this).text() !== ''; }).map(function() { return this.getBoundingClientRect(); }).get();
    return r.some(function(b, k) { return k > 0 && b.left < r[k - 1].right; });
  };
  const thinGrid = function() {
    $('.js-range-slider').each(function() {
      const api = $(this).data('ionRangeSlider');
      if (!api || !this.offsetParent || $(this).data('gridThinned')) return;
      $(this).data('gridThinned', true);
      let n = api.options.grid_num || 4;
      while (overlaps(this) && n > 2) { n = Math.max(2, Math.floor(n * 0.7)); api.update({ grid_num: n }); }
    });
  };
  $(document).on('shiny:connected shown.bs.tab shiny:value', function() { setTimeout(thinGrid, 400); });
})();


$(function () {
  var showProvider = function () {
    $('.ai-provider').each(function () {
      var label = $(this).find('input[type=radio]:checked').parent().text().trim().split(' (')[0];
      $(this).find('.ai-provider-name').text(label);
    });
  };
  $(document).on('change', '.ai-provider input[type=radio]', showProvider);
  $(document).on('shiny:connected shiny:inputchanged', showProvider);
  showProvider();
});

document.addEventListener('keydown', function(event) {
  if (event.key === 'Tab') document.documentElement.classList.add('keyboard-nav');
});
document.addEventListener('mousedown', function() {
  document.documentElement.classList.remove('keyboard-nav');
});
document.addEventListener('touchstart', function() {
  document.documentElement.classList.remove('keyboard-nav');
});
