(function () {
  'use strict';

  // Highlight the nav link for the section currently in view.
  function setupNavHighlight() {
    var links = Array.prototype.slice.call(document.querySelectorAll('.site-nav-links a[href^="#"]'));
    if (!links.length) return;

    var sections = [];
    links.forEach(function (link) {
      var id = link.getAttribute('href').slice(1);
      var section = id ? document.getElementById(id) : null;
      if (section) sections.push(section);
    });
    if (!sections.length) return;

    function setActive(id) {
      links.forEach(function (link) {
        var active = link.getAttribute('href') === '#' + id;
        link.classList.toggle('is-active', active);
        if (active) link.setAttribute('aria-current', 'true');
        else link.removeAttribute('aria-current');
      });
    }

    function update() {
      var scrollY = window.pageYOffset || document.documentElement.scrollTop || 0;
      var probe = scrollY + 100;
      var current = sections[0].id;
      sections.forEach(function (section) {
        if (section.offsetTop <= probe) current = section.id;
      });
      if (scrollY > 20 && window.innerHeight + scrollY >= document.documentElement.scrollHeight - 2) {
        current = sections[sections.length - 1].id;
      }
      setActive(current);
    }

    var ticking = false;
    window.addEventListener('scroll', function () {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(function () {
          update();
          ticking = false;
        });
      }
    }, { passive: true });
    window.addEventListener('resize', update);
    update();
  }

  // Click-to-toggle preview videos, lazily fetched only on click.
  function setupVideoToggles() {
    var buttons = document.querySelectorAll('.media-toggle');
    if (!buttons.length) return;

    buttons.forEach(function (btn) {
      var column = btn.closest ? btn.closest('.column') : null;
      var cell = column ? column.querySelector('.publication-mediacell') : null;
      if (!cell) return;

      var video = cell.querySelector('video');
      var img = cell.querySelector('img');
      if (!video || !img) return;

      var label = btn.querySelector('.media-toggle-label');
      var icon = btn.querySelector('i');

      function setButton(state) {
        if (!icon) return;
        if (state === 'loading') {
          icon.className = 'fas fa-spinner fa-spin';
          if (label) label.textContent = 'Loading';
        } else if (state === 'playing') {
          icon.className = 'fas fa-image';
          if (label) label.textContent = 'Image';
        } else {
          icon.className = 'fas fa-play';
          if (label) label.textContent = 'GIF';
        }
      }

      function revealVideo() {
        video.style.display = 'inline-block';
        img.style.display = 'none';
        cell.classList.add('is-playing');
        setButton('playing');
      }

      function showImage() {
        video.pause();
        video.style.display = 'none';
        img.style.display = '';
        cell.classList.remove('is-playing');
        setButton('play');
      }

      // Chain two clips back-to-back when a second preview is supplied.
      video.addEventListener('ended', function () {
        if (!video.dataset.src2) return;
        var playingSecond = video.dataset.playingSecond === '1';
        video.src = playingSecond ? video.dataset.src : video.dataset.src2;
        video.dataset.playingSecond = playingSecond ? '0' : '1';
        var playing = video.play();
        if (playing && typeof playing.catch === 'function') playing.catch(function () {});
      });

      btn.addEventListener('click', function (e) {
        e.preventDefault();
        e.stopPropagation();

        if (cell.classList.contains('is-playing')) {
          showImage();
          return;
        }

        setButton('loading');

        if (video.dataset.src && !video.getAttribute('src')) {
          video.preload = 'auto';
          video.dataset.playingSecond = '0';
          video.src = video.dataset.src;
        }

        var onPlaying = function () {
          video.removeEventListener('playing', onPlaying);
          revealVideo();
        };
        video.addEventListener('playing', onPlaying);

        var playing = video.play();
        if (playing && typeof playing.catch === 'function') {
          playing.catch(function () {
            video.removeEventListener('playing', onPlaying);
            setButton('play');
          });
        }
      });
    });
  }

  function init() {
    setupNavHighlight();
    setupVideoToggles();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
