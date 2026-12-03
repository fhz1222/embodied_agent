const clips = {
  normal: {
    source: "LIBERO · Phase 0",
    title: "把两件物品放进篮子",
    detail: "从左边看机械臂相对桌面的位置，从右边看夹爪附近发生了什么。",
    chapters: [
      [0, "观察桌面", "右侧是装在机械臂上的相机，画面会随着夹爪移动。"],
      [14, "带起第一件物品", "留意右侧画面里夹爪附近的物品，以及左侧篮子的位置。"],
      [20, "移动到篮子上方", "对照两边画面，看看夹爪是怎样靠近篮子的。"],
      [35, "处理第二件物品", "一次完整任务包含多次抓取、搬运和放置。"],
      [52, "查看篮子", "看到机械臂松手后，还可以检查物品最终落在了哪里。"],
    ],
  },
  fail: {
    source: "robosuite · Phase 0 · 方块对照",
    title: "方块滑落，回合结束",
    detail: "测试脚本在搬运中临时降低夹爪和方块之间的摩擦，制造滑落。这个回合禁止重试。",
    chapters: [
      [0, "观察初始位置", "记住桌面上红色方块的位置。"],
      [7, "夹着方块搬运", "右侧可以看到红色方块处在夹爪之间。"],
      [9, "观察滑落", "继续播放一小段，留意方块离开夹爪。"],
      [12, "查看回合结果", "方块留在桌面，机械臂没有再次抓取。"],
    ],
  },
  recover: {
    source: "robosuite · Phase 0 · 方块对照",
    title: "方块滑落，重新抓取",
    detail: "这次允许重试。脚本根据夹爪开度发现没夹住，再重新定位方块。",
    chapters: [
      [0, "观察初始位置", "和不重试的录像使用同一个回合种子。"],
      [9, "观察同一次滑落", "留意右侧画面中方块离开夹爪。"],
      [16, "回到落点附近", "机械臂重新靠近桌面上的方块。"],
      [21, "第二次抓取", "夹爪再次夹住方块，接着搬运。"],
      [32, "放下方块", "夹爪松开，结束这次恢复后的放置。"],
    ],
  },
};

const video = document.querySelector("#recording");
const choiceButtons = [...document.querySelectorAll("[data-case]")];
const chapters = document.querySelector("#chapters");
const chapterNote = document.querySelector("#chapter-note");
const errorMessage = document.querySelector("#media-error");
let currentKey = "normal";
let activeChapter = -1;

function formatTime(seconds) {
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

function showChapter(index) {
  if (index === activeChapter) return;
  activeChapter = index;
  [...chapters.children].forEach((button, number) => {
    if (number === index) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  });
  chapterNote.textContent = clips[currentKey].chapters[index][2];
}

function syncChapter() {
  const index = clips[currentKey].chapters.findLastIndex(([second]) => second <= video.currentTime);
  showChapter(Math.max(index, 0));
}

function renderClip(key) {
  const clip = clips[key];
  currentKey = key;
  activeChapter = -1;
  document.querySelector("#source").textContent = clip.source;
  document.querySelector("#clip-title").textContent = clip.title;
  document.querySelector("#clip-detail").textContent = clip.detail;
  document.querySelector("#direct-video").href = `media/${key}.mp4`;
  errorMessage.hidden = true;
  choiceButtons.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.case === key)));
  chapters.replaceChildren(...clip.chapters.map(([second, label], index) => {
    const button = document.createElement("button");
    button.type = "button";
    const time = document.createElement("time");
    time.textContent = formatTime(second);
    time.dateTime = `PT${second}S`;
    button.append(time, document.createTextNode(label));
    button.addEventListener("click", () => {
      video.currentTime = second;
      showChapter(index);
    });
    return button;
  }));
  showChapter(0);
}

choiceButtons.forEach((button) => button.addEventListener("click", () => {
  const key = button.dataset.case;
  if (key === currentKey) return;
  video.pause();
  renderClip(key);
  video.poster = `media/${key}.jpg`;
  video.src = `media/${key}.mp4`;
  video.load();
}));
video.addEventListener("timeupdate", syncChapter);
video.addEventListener("error", () => { errorMessage.hidden = false; });
renderClip(currentKey);
