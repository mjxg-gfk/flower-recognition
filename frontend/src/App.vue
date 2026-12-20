<template>
  <!-- ============ 登录页 ============ -->
  <div v-if="!user" class="login-wrap">
    <form class="login-card" @submit.prevent="doLogin">
      <h1>花卉识别系统</h1>
      <p class="muted">登录后按账号角色进入不同界面</p>
      <div class="login-roles">
        <span class="login-role login-role-admin">
          <b>管理员</b>深色管理控制台：全局记录 / 用户管理 / 统计导出
        </span>
        <span class="login-role login-role-user">
          <b>普通用户</b>花卉主题用户端：识别 / 图鉴 / 百科 / 我的记录
        </span>
      </div>
      <label class="field">
        <span>用户名</span>
        <input v-model.trim="loginForm.username" autocomplete="username" placeholder="请输入用户名">
      </label>
      <label class="field">
        <span>密码</span>
        <input v-model="loginForm.password" type="password" autocomplete="current-password" placeholder="请输入密码">
      </label>
      <p v-if="loginError" class="error">{{ loginError }}</p>
      <button class="btn primary wide" :disabled="loginBusy">
        {{ loginBusy ? '登录中…' : '登录' }}
      </button>
      <p class="muted small">默认账号：admin / 123456（管理员）· user / 123456（普通用户）</p>
    </form>
  </div>

  <!-- ============ 主界面 ============ -->
  <div v-else class="page" :class="isAdmin ? 'admin-mode' : 'user-mode'">
    <header class="hero" :class="{ 'hero-admin': isAdmin }">
      <div>
        <h1>
          <span class="role-mark" :class="isAdmin ? 'role-mark-admin' : 'role-mark-user'" aria-hidden="true"></span>
          {{ isAdmin ? '花卉识别系统 · 管理控制台' : '花卉识别系统' }}
          <span class="chip" :class="isAdmin ? 'chip-admin' : 'chip-user'">
            {{ isAdmin ? 'ADMIN 管理端' : 'USER 用户端' }}
          </span>
        </h1>
        <p class="sub">
          {{ isAdmin ? '全局视图：可查看所有用户的识别记录、管理账号、导出全局统计；此处的操作会影响所有用户。' : '前台视图：上传或拍照识别，记录只保存在你自己的历史里。' }}
        </p>
      </div>
      <div class="hero-right">
        <span class="status" :class="healthClass">{{ healthText }}</span>
        <span class="userchip" :class="{ 'userchip-admin': isAdmin }">
          <span class="avatar" aria-hidden="true">{{ (user.username || '?').slice(0, 1).toUpperCase() }}</span>
          {{ user.username }}（{{ user.role_label }}）
          <button class="link" @click="logout">退出</button>
        </span>
      </div>
    </header>

    <!-- 管理端专属提示条：与用户端形成明显区隔 -->
    <div v-if="isAdmin" class="admin-strip">
      <span class="admin-strip-tag">管理员模式</span>
      <span>当前展示的是全局数据：记录为全部用户、统计为全局汇总；执行「清空记录」「删除用户」等操作前请先确认。</span>
      <button class="link" @click="switchNav('overview')">返回管理概览 →</button>
    </div>

    <!-- 顶部导航标签栏 -->
    <nav class="nav-bar" :class="{ 'nav-bar-admin': isAdmin }">
      <button
        v-for="t in navItems"
        :key="t.key"
        class="nav-tab"
        :class="{ active: nav === t.key, 'nav-tab-admin': t.adminOnly }"
        @click="switchNav(t.key)"
      >
        {{ t.label }}
        <span v-if="t.adminOnly" class="nav-tag">管理</span>
      </button>
    </nav>

    <main v-if="nav === 'recognize'" class="grid">
      <!-- 上传/拍照 + 识别 -->
      <section class="card">
        <div class="card-head">
          <h2>图片识别</h2>
          <div class="tabs">
            <button class="tab" :class="{ active: mode === 'upload' }" @click="switchMode('upload')">
              上传图片
            </button>
            <button class="tab" :class="{ active: mode === 'camera' }" @click="switchMode('camera')">
              摄像头拍照
            </button>
          </div>
        </div>

        <label
          v-if="mode === 'upload'"
          class="dropzone"
          :class="{ drag: dragOver }"
          @dragover.prevent="dragOver = true"
          @dragleave.prevent="dragOver = false"
          @drop.prevent="onDrop"
        >
          <input ref="fileInput" type="file" accept="image/*" multiple hidden @change="onSelect">
          <!-- 识别中加载动画 -->
          <div v-if="loading" class="loading-overlay">
            <span class="flower-spinner"></span>
            <span>正在识别，请稍候…</span>
          </div>
          <!-- 昔涟吉祥物：坐在识别框上，星穹点缀 -->
          <div class="mascot-wrap" aria-hidden="true">
            <span class="star s1"></span>
            <span class="star s2"></span>
            <span class="star s3"></span>
            <span class="star s4"></span>
            <img class="mascot" :src="xilianImg" alt="昔涟">
            <span class="mascot-name">昔涟</span>
          </div>
          <img v-if="previewUrl" :src="previewUrl" alt="预览">
          <div v-else-if="files.length > 1" class="placeholder">
            <strong>已选择 {{ files.length }} 张图片</strong>
            <span>点击「批量识别」逐张识别并入库</span>
          </div>
          <div v-else class="placeholder">
            <strong>点击选择图片</strong>
            <span>支持多选，一次最多 10 张；也可以把图片拖到这里</span>
          </div>
        </label>

        <div v-else class="camera">
          <div v-if="devices.length > 1" class="camera-pick">
            <span>摄像头：</span>
            <select v-model="currentDeviceId" @change="onDeviceChange">
              <option v-for="d in devices" :key="d.deviceId" :value="d.deviceId">
                {{ d.label || '摄像头' }}
              </option>
            </select>
          </div>
          <video ref="videoEl" autoplay playsinline muted></video>
          <img v-if="previewUrl" :src="previewUrl" class="shot" alt="拍照预览">
          <div class="actions">
            <button v-if="!cameraOn" class="btn primary" @click="startCamera()">打开电脑摄像头</button>
            <button v-else class="btn primary" @click="capture">拍照</button>
            <button v-if="cameraOn" class="btn ghost" @click="stopCamera">关闭摄像头</button>
          </div>
          <p v-if="cameraBusy" class="muted">正在请求摄像头权限，请在浏览器弹窗里点「允许」…</p>
          <p v-if="cameraError" class="error">{{ cameraError }}</p>
        </div>

        <div class="actions">
          <button class="btn primary" :class="{ 'btn-busy': loading }" :disabled="!files.length || loading" @click="predict">
            {{ loading ? '识别中…' : (files.length > 1 ? `批量识别（${files.length} 张）` : '开始识别') }}
          </button>
          <button class="btn ghost" :disabled="!files.length" @click="reset">清空</button>
        </div>
        <p v-if="error" class="error">{{ error }}</p>
      </section>

      <!-- 识别结果 -->
      <section class="card">
        <h2>识别结果</h2>
        <div v-if="result" class="result">
          <div class="flower">{{ result.name_cn }}</div>
          <div class="en">{{ result.class }}</div>
          <div class="bar">
            <span :style="{ width: (result.confidence * 100).toFixed(1) + '%' }"></span>
          </div>
          <img v-if="result.image_url" :src="result.image_url" class="result-img" alt="识别原图">
          <dl>
            <div>
              <dt>置信度</dt>
              <dd>{{ (result.confidence * 100).toFixed(2) }}%</dd>
            </div>
            <div>
              <dt>推理耗时</dt>
              <dd>{{ result.elapsed_ms }} ms</dd>
            </div>
            <div>
              <dt>记录编号</dt>
              <dd>#{{ result.record_id }}</dd>
            </div>
          </dl>
          <p v-if="result.confidence < 0.45" class="risk risk-high">
            可信度较低（{{ (result.confidence * 100).toFixed(1) }}%）：结果可能认错，建议换角度、光线重拍，或对照下方图鉴核对。
          </p>
          <p v-else-if="result.confidence < 0.7" class="risk risk-mid">
            结果有一定不确定性（{{ (result.confidence * 100).toFixed(1) }}%）：建议多拍几张对比，或对照图鉴核对特征。
          </p>
          <div class="actions">
            <button class="btn ghost small" @click="shareCard">生成分享卡片</button>
          </div>
        </div>
        <table v-else-if="batchResults.length" class="batch-table">
          <thead>
            <tr>
              <th>文件</th>
              <th>类别</th>
              <th>置信度</th>
              <th>记录</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(b, i) in batchResults" :key="i">
              <td>{{ b.filename }}</td>
              <td>
                <span v-if="b.error" class="error-inline">{{ b.error }}</span>
                <template v-else>{{ b.name_cn }}（{{ b.class }}）</template>
              </td>
              <td>{{ b.error ? '-' : (b.confidence * 100).toFixed(2) + '%' }}</td>
              <td>{{ b.error ? '-' : '#' + b.record_id }}</td>
            </tr>
          </tbody>
        </table>
        <p v-else class="muted">还没有识别结果，先在左侧上传一张图片。</p>
      </section>
    </main>

    <!-- 快速概览：最近识别 / 分类统计 / 热门花卉 -->
    <section v-if="nav === 'recognize'" class="card">
      <h2>快速概览</h2>
      <div class="overview-grid">
        <div class="ov-col">
          <div class="ov-title">最近识别</div>
          <div v-if="records.length" class="ov-rows">
            <div v-for="r in records.slice(0, 5)" :key="r.id" class="ov-row">
              <span class="ov-time">{{ r.created_at.slice(5, 16) }}</span>
              <span class="ov-name">{{ r.name_cn }}</span>
              <span class="ov-conf">{{ (r.confidence * 100).toFixed(1) }}%</span>
            </div>
          </div>
          <p v-else class="muted">还没有识别记录，上传一张图片试试。</p>
          <button class="link" @click="switchNav('records')">查看全部记录 →</button>
        </div>
        <div class="ov-col">
          <div class="ov-title">分类统计</div>
          <div v-if="stats.classes.length" class="ov-chips">
            <span v-for="s in stats.classes" :key="s.class" class="ov-chip">
              {{ s.name_cn }} <strong>{{ s.count }}</strong>
            </span>
          </div>
          <p v-else class="muted">暂无统计数据。</p>
          <button class="link" @click="switchNav('stats')">查看完整统计 →</button>
        </div>
        <div class="ov-col">
          <div class="ov-title">热门花卉</div>
          <div class="ov-flowers">
            <button v-for="f in flowerList" :key="f.class" class="ov-flower" @click="goFlower(f.class)">
              {{ f.name_cn }}
              <span class="dot" :class="f.toxicity_level"></span>
            </button>
          </div>
          <button class="link" @click="switchNav('gallery')">查看花卉图鉴 →</button>
        </div>
      </div>
    </section>

    <!-- 花卉图鉴与详情 -->
    <section v-if="nav === 'gallery'" class="card">
      <div class="card-head">
        <h2>花卉图鉴</h2>
        <span class="muted">点击花名查看学名、科属、花期、产地、花语、毒性提示与养护指导</span>
      </div>
      <div class="flower-toolbar">
        <input v-model.trim="flowerQ" class="ency-search" placeholder="搜索花名 / 学名 / 科…">
      </div>
      <div class="flower-tabs">
        <button
          v-for="f in filteredFlowers"
          :key="f.class"
          class="flower-tab"
          :class="{ active: activeFlower && activeFlower.class === f.class }"
          @click="selectFlower(f.class)"
        >
          {{ f.name_cn }}
          <span class="dot" :class="f.toxicity_level"></span>
        </button>
        <p v-if="!filteredFlowers.length" class="muted">没有找到与「{{ flowerQ }}」匹配的花卉。</p>
      </div>
      <div v-if="activeFlower" class="detail">
        <div class="detail-head">
          <div>
            <strong class="detail-name">{{ activeFlower.name_cn }}</strong>
            <em class="detail-sci">{{ activeFlower.scientific_name }}</em>
          </div>
          <span class="tox" :class="activeFlower.toxicity_level">{{ activeFlower.toxicity }}</span>
        </div>
        <dl class="detail-grid">
          <div>
            <dt>科属</dt>
            <dd>{{ activeFlower.family }} / {{ activeFlower.genus }}</dd>
          </div>
          <div>
            <dt>花期</dt>
            <dd>{{ activeFlower.blooming }}</dd>
          </div>
          <div>
            <dt>产地</dt>
            <dd>{{ activeFlower.origin }}</dd>
          </div>
          <div>
            <dt>花语</dt>
            <dd>{{ activeFlower.flower_language }}</dd>
          </div>
          <div class="wide">
            <dt>毒性提示</dt>
            <dd>{{ activeFlower.toxicity_note }}</dd>
          </div>
          <div class="wide">
            <dt>形态特征</dt>
            <dd>{{ activeFlower.description }}</dd>
          </div>
        </dl>
        <div v-if="activeFlower.care" class="care-box">
          <h3>养护指导</h3>
          <dl class="detail-grid care-grid">
            <div>
              <dt>光照</dt>
              <dd>{{ activeFlower.care.light }}</dd>
            </div>
            <div>
              <dt>浇水</dt>
              <dd>{{ activeFlower.care.water }}</dd>
            </div>
            <div>
              <dt>土壤</dt>
              <dd>{{ activeFlower.care.soil }}</dd>
            </div>
            <div>
              <dt>温度</dt>
              <dd>{{ activeFlower.care.temperature }}</dd>
            </div>
            <div class="wide">
              <dt>养护要点</dt>
              <dd>{{ activeFlower.care.tips }}</dd>
            </div>
          </dl>
        </div>
      </div>
      <p v-else class="muted">还没有选择花卉，点上面的花名试试。</p>
    </section>

    <!-- 花卉百科：分类/季节检索 + 相似花种对比 -->
    <section v-if="nav === 'ency'" class="card">
      <div class="card-head">
        <h2>花卉百科</h2>
        <span class="muted">按分类、季节检索 {{ encyList.length }} 种花卉，点击卡片看科普资料，最多选 4 种并排对比</span>
      </div>

      <div class="ency-toolbar">
        <input v-model.trim="encyQ" class="ency-search" placeholder="搜索花名 / 学名 / 科 / 花语…">
        <select v-model="encyCategory">
          <option value="">全部分类</option>
          <option v-for="c in encyCategories" :key="c" :value="c">{{ c }}</option>
        </select>
        <div class="season-group">
          <button
            v-for="s in ['', '春', '夏', '秋', '冬']"
            :key="s"
            class="season-btn"
            :class="{ active: encySeason === s }"
            @click="encySeason = s"
          >{{ s || '全部季节' }}</button>
        </div>
      </div>

      <div class="ency-grid">
        <button
          v-for="f in encyFiltered"
          :key="f.class"
          class="ency-card"
          :class="{ active: encyActive && encyActive.class === f.class }"
          @click="selectEncy(f.class)"
        >
          <div class="ency-name">
            {{ f.name_cn }}
            <span class="dot" :class="f.toxicity_level"></span>
          </div>
          <div class="ency-sci">{{ f.scientific_name }}</div>
          <div class="ency-meta">
            <span class="tag">{{ f.category }}</span>
            <span v-for="s in f.seasons" :key="s" class="tag">{{ s }}季</span>
          </div>
          <div class="ency-bloom">花期 {{ f.blooming }}</div>
        </button>
        <p v-if="!encyFiltered.length" class="muted">没有符合条件的花卉，换个关键词或筛选条件试试。</p>
      </div>

      <div v-if="encyCompare.length" class="compare-bar">
        <span class="muted">
          已选对比：<strong v-for="(c, i) in encyCompare" :key="c">{{ encyCompareNames[c] }}<template v-if="i < encyCompare.length - 1">、</template></strong>
        </span>
        <button class="btn primary small" :disabled="encyCompare.length < 2" @click="doCompare">开始对比</button>
        <button class="btn ghost small" @click="clearCompare">清空</button>
      </div>

      <div v-if="encyCompareData" class="compare-box">
        <div class="compare-head">
          <h3>相似花种对比</h3>
          <button class="link" @click="encyCompareData = null">收起</button>
        </div>
        <div class="compare-scroll">
          <table class="compare-table">
            <thead>
              <tr>
                <th>对比项</th>
                <th v-for="c in encyCompareData.items" :key="c.class">{{ c.name_cn }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in compareRows" :key="row.key">
                <th>{{ row.label }}</th>
                <td v-for="c in encyCompareData.items" :key="c.class">
                  {{ Array.isArray(c[row.key]) ? c[row.key].map((s) => s + '季').join('、') : c[row.key] }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div v-if="encyActive" class="detail ency-detail">
        <div class="detail-head">
          <div>
            <strong class="detail-name">{{ encyActive.name_cn }}</strong>
            <em class="detail-sci">{{ encyActive.scientific_name }}</em>
          </div>
          <span class="tox" :class="encyActive.toxicity_level">{{ encyActive.toxicity }}</span>
        </div>
        <dl class="detail-grid">
          <div>
            <dt>科属</dt>
            <dd>{{ encyActive.family }} / {{ encyActive.genus }}</dd>
          </div>
          <div>
            <dt>分类</dt>
            <dd>{{ encyActive.category }}</dd>
          </div>
          <div>
            <dt>花期</dt>
            <dd>{{ encyActive.blooming }}</dd>
          </div>
          <div>
            <dt>季节</dt>
            <dd>{{ encyActive.seasons.map((s) => s + '季').join('、') }}</dd>
          </div>
          <div>
            <dt>产地</dt>
            <dd>{{ encyActive.origin }}</dd>
          </div>
          <div>
            <dt>花语</dt>
            <dd>{{ encyActive.flower_language }}</dd>
          </div>
          <div class="wide">
            <dt>毒性提示</dt>
            <dd>{{ encyActive.toxicity_note }}</dd>
          </div>
          <div class="wide">
            <dt>形态特征</dt>
            <dd>{{ encyActive.description }}</dd>
          </div>
        </dl>
        <div v-if="encyActive.confusable.length" class="confusable-box">
          <div>
            <strong>易混淆花种：</strong>
            <button
              v-for="c in encyActive.confusable"
              :key="c.class"
              class="link"
              @click="toggleCompare(c.class)"
            >{{ c.name_cn }}</button>
            <button class="btn ghost small" @click="toggleCompare(encyActive.class)">
              {{ encyCompare.includes(encyActive.class) ? '移出对比' : '加入对比' }}
            </button>
          </div>
          <p class="muted small">区分要点：{{ encyActive.contrast }}</p>
        </div>
        <div v-if="encyActive.care" class="care-box">
          <h3>养护指导</h3>
          <dl class="detail-grid care-grid">
            <div>
              <dt>光照</dt>
              <dd>{{ encyActive.care.light }}</dd>
            </div>
            <div>
              <dt>浇水</dt>
              <dd>{{ encyActive.care.water }}</dd>
            </div>
            <div>
              <dt>土壤</dt>
              <dd>{{ encyActive.care.soil }}</dd>
            </div>
            <div>
              <dt>温度</dt>
              <dd>{{ encyActive.care.temperature }}</dd>
            </div>
            <div class="wide">
              <dt>养护要点</dt>
              <dd>{{ encyActive.care.tips }}</dd>
            </div>
          </dl>
        </div>
      </div>
      <p v-else class="muted">点上面的花卉卡片，查看学名、科属、花语、养护指导与易混淆花种的区分要点。</p>
    </section>

    <!-- 花园助手：病害诊断 -->
    <section v-if="nav === 'garden'" class="card">
      <div class="card-head">
        <h2>病害诊断</h2>
        <span class="muted">看花叶状态 → 判断常见病虫害 → 给处理办法（共 {{ diseaseList.length }} 种常见问题）</span>
      </div>
      <div class="disease-tags">
        <button
          v-for="t in ['', ...diseaseTags]"
          :key="t"
          class="season-btn"
          :class="{ active: diseaseTag === t }"
          @click="diseaseTag = t"
        >{{ t || '全部' }}</button>
      </div>
      <div class="disease-grid">
        <div v-for="d in diseaseFiltered" :key="d.key" class="disease-card">
          <strong class="disease-name">{{ d.name }}</strong>
          <p class="disease-symptoms">{{ d.symptoms }}</p>
          <p class="muted small">病因：{{ d.cause }}</p>
          <p class="disease-treat"><strong>处理：</strong>{{ d.treatment }}</p>
          <p class="muted small">预防：{{ d.prevent }}</p>
        </div>
        <p v-if="!diseaseFiltered.length" class="muted">没有匹配的症状，换个关键词试试。</p>
      </div>
    </section>

    <!-- 花园助手：花期预测 -->
    <section v-if="nav === 'garden'" class="card">
      <div class="card-head">
        <h2>花期预测</h2>
        <span class="muted">选品种和所在地区，预估开花时间（基准花期 + 地区气候修正）</span>
      </div>
      <div class="bloom-picker">
        <select v-model="bloomCls" @change="doBloom">
          <option v-for="f in encyList" :key="f.class" :value="f.class">{{ f.name_cn }}（{{ f.blooming }}）</option>
        </select>
        <select v-model="bloomRegion" @change="doBloom">
          <option v-for="r in bloomRegions" :key="r" :value="r">{{ r }}</option>
        </select>
      </div>
      <p v-if="bloomResult" class="bloom-result">
        <strong>{{ bloomResult.name_cn }}</strong>（基准花期 {{ bloomResult.blooming }}）在<strong>{{ bloomResult.region }}</strong>：{{ bloomResult.adjust }}。<br>
        <em>{{ bloomResult.estimate }}</em>
      </p>
    </section>

    <!-- 花园助手：地区花卉推荐 -->
    <section v-if="nav === 'garden'" class="card">
      <div class="card-head">
        <h2>地区花卉推荐</h2>
        <span class="muted">选所在地区，看本地常见野生 / 观赏花卉，点击可查百科详情</span>
      </div>
      <div class="season-group">
        <button
          v-for="r in regionList"
          :key="r.name"
          class="season-btn"
          :class="{ active: region === r.name }"
          @click="region = r.name"
        >{{ r.name }}</button>
      </div>
      <div v-if="regionData" class="region-box">
        <p class="muted">{{ regionData.intro }}</p>
        <div class="region-grid">
          <button v-for="it in regionData.items" :key="it.class" class="region-item" @click="openEncy(it.class)">
            <strong>{{ it.name_cn }}</strong>
            <span class="tag">{{ it.type }}</span>
            <span class="muted small">{{ it.reason }} · 花期 {{ it.blooming }}</span>
          </button>
        </div>
      </div>
    </section>

    <!-- 管理概览（仅管理员，用户端没有这一页） -->
    <section v-if="isAdmin && nav === 'overview'" class="admin-dash">
      <div class="kpi-grid">
        <div class="kpi">
          <span>账号总数</span>
          <strong>{{ users.length }}</strong>
          <em>含管理员 {{ adminCount }} 个</em>
        </div>
        <div class="kpi">
          <span>全局识别次数</span>
          <strong>{{ stats.total_records }}</strong>
          <em>全部用户累计</em>
        </div>
        <div class="kpi">
          <span>平均置信度</span>
          <strong>{{ avgConfidence }}</strong>
          <em>按记录条数加权</em>
        </div>
        <div class="kpi">
          <span>覆盖类别</span>
          <strong>{{ stats.classes.length }} / 5</strong>
          <em>已有识别记录的类别</em>
        </div>
      </div>

      <section class="card">
        <div class="card-head">
          <h2>全局分类分布</h2>
          <span class="muted">共 {{ stats.total_records }} 条识别记录</span>
        </div>
        <div v-if="stats.classes.length" class="dist">
          <div v-for="s in stats.classes" :key="s.class" class="dist-row">
            <span class="dist-name">{{ s.name_cn }}</span>
            <div class="dist-bar"><i :style="{ width: distWidth(s.count) }"></i></div>
            <span class="dist-num">{{ s.count }} 条</span>
            <span class="muted small">平均 {{ (s.avg_confidence * 100).toFixed(1) }}%</span>
          </div>
        </div>
        <p v-else class="muted">暂无识别记录，可先到「识别工具」里试一张。</p>
        <div class="admin-actions">
          <button class="btn ghost small" @click="switchNav('stats')">完整统计</button>
          <button class="btn ghost small" @click="switchNav('records')">全部记录</button>
          <button class="btn ghost small" @click="switchNav('users')">用户管理</button>
          <button class="btn ghost small" @click="exportCsv">导出 CSV</button>
          <button class="btn ghost small" @click="refresh">刷新数据</button>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <h2>最近活动</h2>
          <span class="muted">全部用户 · 最近 5 条</span>
        </div>
        <table v-if="records.length">
          <thead>
            <tr>
              <th>时间</th>
              <th>用户</th>
              <th>花卉</th>
              <th>置信度</th>
              <th>耗时</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in records.slice(0, 5)" :key="r.id">
              <td>{{ r.created_at }}</td>
              <td>{{ r.username }}</td>
              <td>{{ r.name_cn }}（{{ r.class }}）</td>
              <td>{{ (r.confidence * 100).toFixed(2) }}%</td>
              <td>{{ r.elapsed_ms }} ms</td>
            </tr>
          </tbody>
        </table>
        <p v-else class="muted">暂无识别记录。</p>
      </section>
    </section>

    <!-- 分类统计 -->
    <section v-if="nav === 'stats'" class="card">
      <div class="card-head">
        <h2>{{ isAdmin ? '全局分类统计' : '我的分类统计' }}</h2>
        <span class="muted">共 {{ stats.total_records }} 条记录</span>
      </div>
      <div class="stats">
        <div v-for="s in stats.classes" :key="s.class" class="stat">
          <span class="stat-name">{{ s.name_cn }}</span>
          <strong>{{ s.count }}</strong>
          <span class="muted">平均 {{ (s.avg_confidence * 100).toFixed(1) }}%</span>
        </div>
        <p v-if="!stats.classes.length" class="muted">暂无统计数据</p>
      </div>
    </section>

    <!-- 识别记录 -->
    <section v-if="nav === 'records'" class="card">
      <div class="card-head">
        <h2>{{ isAdmin ? '全部识别记录' : '我的识别记录' }}</h2>
        <div class="tools">
          <select v-model="cls" @change="page = 1; loadRecords()">
            <option value="">全部类别</option>
            <option value="gardenia">栀子花</option>
            <option value="peony">牡丹</option>
            <option value="plum">梅花</option>
            <option value="rose">玫瑰</option>
            <option value="tulip">郁金香</option>
          </select>
          <select v-model.number="pageSize" @change="page = 1; loadRecords()">
            <option :value="10">每页 10 条</option>
            <option :value="20">每页 20 条</option>
            <option :value="50">每页 50 条</option>
          </select>
          <button class="btn ghost small" @click="exportCsv">导出 CSV</button>
          <button class="btn ghost small danger-btn" :disabled="!selectedIds.length" @click="batchDelete">
            批量删除{{ selectedIds.length ? `（${selectedIds.length}）` : '' }}
          </button>
          <button class="btn ghost small danger-btn" @click="clearAll">清空记录</button>
          <button class="btn ghost small" @click="refresh">刷新</button>
        </div>
      </div>

      <table>
        <thead>
          <tr>
            <th class="check-col">
              <input type="checkbox" :checked="allSelected" @change="toggleAll">
            </th>
            <th>ID</th>
            <th>图片</th>
            <th>时间</th>
            <th v-if="isAdmin">用户</th>
            <th>文件名</th>
            <th>类别</th>
            <th>置信度</th>
            <th>耗时</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in records" :key="r.id">
            <td class="check-col">
              <input type="checkbox" :checked="selectedIds.includes(r.id)" @change="toggleSelect(r.id)">
            </td>
            <td>{{ r.id }}</td>
            <td>
              <a v-if="r.image_url" :href="r.image_url" target="_blank" rel="noopener">
                <img :src="r.image_url" class="thumb" alt="原图">
              </a>
              <span v-else class="muted">-</span>
            </td>
            <td>{{ r.created_at }}</td>
            <td v-if="isAdmin">{{ r.username }}</td>
            <td>{{ r.filename }}</td>
            <td>{{ r.name_cn }}（{{ r.class }}）</td>
            <td>{{ (r.confidence * 100).toFixed(2) }}%</td>
            <td>{{ r.elapsed_ms }} ms</td>
            <td>
              <button class="link danger" @click="removeRecord(r)">删除</button>
            </td>
          </tr>
        </tbody>
      </table>
      <p v-if="!records.length" class="muted">
        {{ isAdmin ? '暂无识别记录。' : '你还没有识别记录，上传一张图片试试。' }}
      </p>
      <div v-if="recordsTotal > 0" class="pager">
        <button class="btn ghost small" :disabled="page <= 1" @click="goPage(page - 1)">‹ 上一页</button>
        <span class="pager-info">第 {{ page }} / {{ totalPages }} 页 · 共 {{ recordsTotal }} 条</span>
        <button class="btn ghost small" :disabled="page >= totalPages" @click="goPage(page + 1)">下一页 ›</button>
      </div>
    </section>

    <!-- 使用帮助 -->
    <section v-if="nav === 'help'" class="card">
      <h2>使用帮助</h2>
      <div class="help-grid">
        <div class="help-item">
          <h3>如何识别花卉</h3>
          <ul>
            <li>在「图片识别」上传照片（支持多选，一次最多 10 张），或切到「摄像头拍照」。</li>
            <li>点「开始识别」，稍等片刻即可看到花名与置信度；批量识别会逐张识别并入库。</li>
            <li>识别完成后会自动在图鉴里展开该花的资料，可直接看花语与养护指导。</li>
          </ul>
        </div>
        <div class="help-item">
          <h3>置信度怎么看</h3>
          <ul>
            <li>置信度 ≥ 70%：结果基本可信。</li>
            <li>45% ~ 70%：有一定不确定性，建议多拍几张对比。</li>
            <li>低于 45%：结果可能认错，建议换角度、光线重拍，或对照图鉴核对。</li>
          </ul>
        </div>
        <div class="help-item">
          <h3>图鉴与百科</h3>
          <ul>
            <li>图鉴收录模型可识别的 5 类花，支持花名搜索、毒性提示与养护指导。</li>
            <li>百科收录 25 种常见花，支持分类 / 季节筛选与关键词搜索，最多 4 种并排对比。</li>
            <li>易混淆花种（如月季与玫瑰）在详情里标了区分要点。</li>
          </ul>
        </div>
        <div class="help-item">
          <h3>花园助手</h3>
          <ul>
            <li>病害诊断：按叶片症状（白粉 / 黄叶 / 蛛网等）点标签，查病因与处理办法。</li>
            <li>花期预测：选花种和地区，预估开花时间。</li>
            <li>地区推荐：选所在地区，看本地常见野生 / 观赏花卉。</li>
          </ul>
        </div>
        <div class="help-item">
          <h3>记录管理</h3>
          <ul>
            <li>识别记录支持按类别筛选、分页浏览、导出 CSV、单条 / 批量 / 清空删除。</li>
            <li>普通用户只能看到和删除自己的记录；管理员可管理全部记录与账号。</li>
          </ul>
        </div>
        <div class="help-item">
          <h3>常见问题</h3>
          <ul>
            <li>识别不准？换清晰正面的照片，避开反光与杂乱背景。</li>
            <li>摄像头打不开？检查浏览器摄像头权限，或换 Chrome / Edge。</li>
            <li>分享卡片在哪？识别成功后点结果卡里的「生成分享卡片」。</li>
          </ul>
        </div>
      </div>
    </section>

    <!-- 修改密码 -->
    <section v-if="nav === 'settings'" class="card">
      <div class="card-head">
        <h2>修改密码</h2>
        <span class="muted">新密码至少 6 位，修改后需重新登录</span>
      </div>
      <form class="inline-form" @submit.prevent="changePassword">
        <input v-model="pwd.old_password" type="password" placeholder="原密码" autocomplete="current-password">
        <input v-model="pwd.new_password" type="password" placeholder="新密码（至少 6 位）" autocomplete="new-password">
        <input v-model="pwd.confirm" type="password" placeholder="确认新密码" autocomplete="new-password">
        <button class="btn primary small" :disabled="pwdBusy">{{ pwdBusy ? '保存中…' : '保存' }}</button>
      </form>
      <p v-if="pwdError" class="error">{{ pwdError }}</p>
      <p v-if="pwdMessage" class="ok-text">{{ pwdMessage }}</p>
    </section>

    <!-- 用户管理（管理端专属页面） -->
    <section v-if="isAdmin && nav === 'users'" class="card">
      <div class="card-head">
        <h2>用户管理</h2>
        <span class="muted">共 {{ users.length }} 个账号 · 普通用户看不到本页面</span>
      </div>
      <form class="inline-form" @submit.prevent="createUser">
        <input v-model.trim="newUser.username" placeholder="用户名（至少 3 位）">
        <input v-model="newUser.password" type="password" placeholder="密码（至少 6 位）">
        <select v-model="newUser.role">
          <option value="user">普通用户</option>
          <option value="admin">管理员</option>
        </select>
        <button class="btn primary small" :disabled="userBusy">新增用户</button>
      </form>
      <p v-if="userError" class="error">{{ userError }}</p>

      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>用户名</th>
            <th>角色</th>
            <th>识别次数</th>
            <th>创建时间</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="u in users" :key="u.id">
            <td>{{ u.id }}</td>
            <td>{{ u.username }}</td>
            <td>{{ u.role_label }}</td>
            <td>{{ u.record_count }}</td>
            <td>{{ u.created_at }}</td>
            <td>
              <button class="link danger" :disabled="u.id === user.id" @click="removeUser(u)">
                {{ u.id === user.id ? '当前账号' : '删除' }}
              </button>
            </td>
          </tr>
        </tbody>
      </table>
    </section>
  </div>
</template>

<script setup>
import { ref, reactive, computed, watch, onMounted, onBeforeUnmount } from 'vue'
import axios from 'axios'
import xilianImg from './assets/xilian_chibi.png'   // 昔涟 Q 版吉祥物（识别框装饰）

// 开发时走 /api（由 vite 代理转发到 8000）；
// 打包成静态文件由 FastAPI 托管时，VITE_API_BASE 为空，请求直接走同源路径。
const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE ?? '/api',
  timeout: 30000
})

// ===== 登录态 =====
const TOKEN_KEY = 'flower_token'
const USER_KEY = 'flower_user'

const token = ref(localStorage.getItem(TOKEN_KEY) || '')
const user = ref(JSON.parse(localStorage.getItem(USER_KEY) || 'null'))
const loginForm = reactive({ username: '', password: '' })
const loginBusy = ref(false)
const loginError = ref('')

const isAdmin = computed(() => user.value?.role === 'admin')

const saveAuth = (data) => {
  token.value = data.token
  user.value = data.user
  localStorage.setItem(TOKEN_KEY, data.token)
  localStorage.setItem(USER_KEY, JSON.stringify(data.user))
  // 登录后按角色进入各自的首页（切换账号时也能纠正上一个角色留下的页面）
  nav.value = data.user?.role === 'admin' ? 'overview' : 'recognize'
}

const clearAuth = () => {
  token.value = ''
  user.value = null
  localStorage.removeItem(TOKEN_KEY)
  localStorage.removeItem(USER_KEY)
  records.value = []
  stats.total_records = 0
  stats.classes = []
  users.value = []
  nav.value = 'recognize'
}

const doLogin = async () => {
  loginError.value = ''
  if (!loginForm.username || !loginForm.password) {
    loginError.value = '请输入用户名和密码'
    return
  }
  loginBusy.value = true
  try {
    const { data } = await api.post('/auth/login', {
      username: loginForm.username,
      password: loginForm.password
    })
    saveAuth(data)
    loginForm.password = ''
    await loadAll()
  } catch (e) {
    loginError.value = e.response?.data?.detail || '登录失败，请检查后端服务'
  } finally {
    loginBusy.value = false
  }
}

const logout = () => {
  stopCamera()
  clearAuth()
  loginForm.username = ''
  loginForm.password = ''
}

// 所有请求自动带上令牌；令牌失效自动退回登录页
api.interceptors.request.use((config) => {
  if (token.value) config.headers.Authorization = `Bearer ${token.value}`
  return config
})
api.interceptors.response.use(
  (res) => res,
  (err) => {
    const status = err.response?.status
    const url = err.config?.url || ''
    if (status === 401 && !url.includes('/auth/login')) {
      clearAuth()
      loginError.value = '登录已过期，请重新登录'
    }
    return Promise.reject(err)
  }
)

// ===== 识别 =====
const fileInput = ref(null)
const file = ref(null)              // 单张：相机拍照或只选一张时使用
const files = ref([])               // 待识别图片列表（支持多选）
const previewUrl = ref('')
const loading = ref(false)
const error = ref('')
const result = ref(null)
const batchResults = ref([])

// ===== 顶部导航标签栏 =====
// 管理端与用户端使用两套标签：管理端以「管理概览 / 用户管理」开头，用户端以「图片识别」开头
const nav = ref('recognize')
const navItems = computed(() => (
  isAdmin.value
    ? [
        { key: 'overview', label: '管理概览', adminOnly: true },
        { key: 'users', label: '用户管理', adminOnly: true },
        { key: 'stats', label: '全局统计' },
        { key: 'records', label: '全部记录' },
        { key: 'recognize', label: '识别工具' },
        { key: 'gallery', label: '花卉图鉴' },
        { key: 'ency', label: '花卉百科' },
        { key: 'settings', label: '账号设置' }
      ]
    : [
        { key: 'recognize', label: '图片识别' },
        { key: 'gallery', label: '花卉图鉴' },
        { key: 'ency', label: '花卉百科' },
        { key: 'garden', label: '花园助手' },
        { key: 'stats', label: '分类统计' },
        { key: 'records', label: '识别记录' },
        { key: 'help', label: '帮助' },
        { key: 'settings', label: '设置' }
      ]
))

const switchNav = (key) => {
  if (key === nav.value) return
  if (nav.value === 'recognize') stopCamera()
  nav.value = key
  // 切页时按需刷新，保证管理端看到的是最新全局数据
  if (key === 'overview') {
    loadStats()
    loadUsers()
    loadRecords()
  } else if (key === 'users') {
    loadUsers()
  } else if (key === 'stats') {
    loadStats()
  } else if (key === 'records') {
    loadRecords()
  }
  window.scrollTo({ top: 0 })
}

// 管理端整套配色与用户端不同：给 body 加类，并回到该角色的默认首页
watch(isAdmin, (v) => {
  document.body.classList.toggle('admin-body', !!v)
  if (user.value) nav.value = v ? 'overview' : 'recognize'
}, { immediate: true })

/** 概览里的花名 → 切到图鉴并打开详情 */
const goFlower = async (cls) => {
  switchNav('gallery')
  await selectFlower(cls)
}

// ===== 花卉图鉴 =====
const flowerList = ref([])
const activeFlower = ref(null)
const flowerQ = ref('')
const filteredFlowers = computed(() => {
  const q = flowerQ.value.trim().toLowerCase()
  if (!q) return flowerList.value
  return flowerList.value.filter((f) =>
    `${f.name_cn} ${f.scientific_name} ${f.family}`.toLowerCase().includes(q)
  )
})

// ===== 修改密码 =====
const pwd = reactive({ old_password: '', new_password: '', confirm: '' })
const pwdBusy = ref(false)
const pwdError = ref('')
const pwdMessage = ref('')

const records = ref([])
const pageSize = ref(10)
const page = ref(1)
const recordsTotal = ref(0)
const cls = ref('')
const totalPages = computed(() => Math.max(1, Math.ceil(recordsTotal.value / pageSize.value)))
const selectedIds = ref([])
const stats = reactive({ total_records: 0, classes: [] })

// ===== 管理端概览指标 =====
const adminCount = computed(() => users.value.filter((u) => u.role === 'admin').length)
const avgConfidence = computed(() => {
  const total = stats.total_records || 0
  if (!total || !stats.classes.length) return '—'
  const weighted = stats.classes.reduce((sum, s) => sum + s.count * s.avg_confidence, 0)
  return (weighted / total * 100).toFixed(1) + '%'
})
const distWidth = (count) => {
  const max = Math.max(...stats.classes.map((s) => s.count), 1)
  return Math.max(6, Math.round(count / max * 100)) + '%'
}
const health = reactive({ ok: false, text: '检测服务状态…' })

// ===== 用户管理（管理员） =====
const users = ref([])
const newUser = reactive({ username: '', password: '', role: 'user' })
const userBusy = ref(false)
const userError = ref('')

// ===== 摄像头拍照 =====
const mode = ref('upload')          // upload | camera
const dragOver = ref(false)         // 拖拽悬停高亮
const videoEl = ref(null)
const cameraOn = ref(false)
const cameraBusy = ref(false)
const cameraError = ref('')
const devices = ref([])             // 电脑上的所有摄像头
const currentDeviceId = ref('')
let stream = null

/** 枚举本机摄像头；授权后 label 才有值 */
const listDevices = async () => {
  try {
    const all = await navigator.mediaDevices.enumerateDevices()
    devices.value = all.filter((d) => d.kind === 'videoinput')
    const track = stream?.getVideoTracks?.()[0]
    if (track) currentDeviceId.value = track.getSettings().deviceId || ''
  } catch (e) {
    console.warn('枚举摄像头失败:', e)
  }
}

const switchMode = (next) => {
  if (next === mode.value) return
  if (mode.value === 'camera') stopCamera()
  mode.value = next
  reset()
}

const startCamera = async (deviceId) => {
  cameraError.value = ''
  cameraBusy.value = true
  if (!navigator.mediaDevices?.getUserMedia) {
    cameraError.value = '当前浏览器不支持摄像头，请用 Chrome / Edge 打开'
    cameraBusy.value = false
    return
  }
  stopCamera()
  const timer = setTimeout(() => {
    if (!cameraOn.value) {
      cameraError.value = '等待摄像头授权超时：检查地址栏的摄像头权限是否被拒绝，或摄像头是否被其它程序占用'
      cameraBusy.value = false
    }
  }, 8000)
  try {
    // 指定了设备就用 exact，否则让浏览器挑默认的那颗（笔记本一般是自带摄像头）
    const constraints = deviceId
      ? { video: { deviceId: { exact: deviceId } }, audio: false }
      : { video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false }
    stream = await navigator.mediaDevices.getUserMedia(constraints)
    videoEl.value.srcObject = stream
    await videoEl.value.play()
    cameraOn.value = true
    await listDevices()
  } catch (e) {
    // exact 失败（设备被拔掉/索引变了）时退回默认摄像头再试一次
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      videoEl.value.srcObject = stream
      await videoEl.value.play()
      cameraOn.value = true
      await listDevices()
    } catch (e2) {
      cameraError.value = '打开摄像头失败：' + (e2.message || e2.name) + '（检查是否被占用或未授权）'
    }
  } finally {
    clearTimeout(timer)
    cameraBusy.value = false
  }
}

/** 下拉框切换摄像头 */
const onDeviceChange = () => startCamera(currentDeviceId.value)

const stopCamera = () => {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop())
    stream = null
  }
  if (videoEl.value) videoEl.value.srcObject = null
  cameraOn.value = false
}

/** 从视频里截一帧，转成 File 后走和上传完全一样的识别流程 */
const capture = () => {
  const video = videoEl.value
  if (!video || !video.videoWidth) {
    cameraError.value = '画面还没准备好，等一两秒再拍'
    return
  }
  const canvas = document.createElement('canvas')
  canvas.width = video.videoWidth
  canvas.height = video.videoHeight
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height)
  canvas.toBlob((blob) => {
    if (!blob) {
      cameraError.value = '拍照失败，请重试'
      return
    }
    useFile(new File([blob], `camera_${Date.now()}.jpg`, { type: 'image/jpeg' }))
  }, 'image/jpeg', 0.92)
}

const healthClass = computed(() => (health.ok ? 'ok' : 'bad'))
const healthText = computed(() => health.text)

/** 健康检查：顺便确认 MySQL 是否连上 */
const checkHealth = async () => {
  try {
    const { data } = await api.get('/health')
    const dbOk = data.database_ok === true
    health.ok = dbOk
    health.text = dbOk
      ? `${data.arch} · ${data.device} · 数据库正常`
      : `服务在跑，但数据库异常：${data.database_ok}`
  } catch (e) {
    health.ok = false
    health.text = '后端未启动（先运行 11.serve_api_mysql.py）'
  }
}

const loadRecords = async () => {
  try {
    const params = { limit: pageSize.value, offset: (page.value - 1) * pageSize.value }
    if (cls.value) params.cls = cls.value
    const { data } = await api.get('/records', { params })
    records.value = data.items
    recordsTotal.value = data.total
    selectedIds.value = []
    // 当前页被删空后回退到最后一页
    if (!data.items.length && page.value > 1) {
      page.value = Math.max(1, Math.ceil(data.total / pageSize.value))
      if (page.value > 1) {
        await loadRecords()
        return
      }
    }
  } catch (e) {
    console.error('获取识别记录失败:', e)
    error.value = '获取识别记录失败，请检查后端服务'
  }
}

const goPage = (p) => {
  if (p < 1 || p > totalPages.value || p === page.value) return
  page.value = p
  loadRecords()
}

const loadStats = async () => {
  try {
    const { data } = await api.get('/stats')
    stats.total_records = data.total_records
    stats.classes = data.classes
  } catch (e) {
    console.error('获取统计失败:', e)
  }
}

const loadUsers = async () => {
  if (!isAdmin.value) return
  try {
    const { data } = await api.get('/admin/users')
    users.value = data.items
  } catch (e) {
    console.error('获取用户列表失败:', e)
  }
}

/** 花卉图鉴：列表 + 按类别查详情（公开资料，无需令牌也能取） */
const loadFlowers = async () => {
  try {
    const { data } = await api.get('/flowers')
    flowerList.value = data.items
  } catch (e) {
    console.error('获取花卉图鉴失败:', e)
  }
}

const selectFlower = async (cls) => {
  try {
    const { data } = await api.get(`/flowers/${cls}`)
    activeFlower.value = data
  } catch (e) {
    console.error('获取花卉详情失败:', e)
  }
}

/** 花卉百科：检索（分类/季节/关键词）+ 详情 + 相似花种对比 */
const encyList = ref([])
const encyCategories = ref(['木本花卉', '草本花卉', '水生花卉'])
const encyQ = ref('')
const encyCategory = ref('')
const encySeason = ref('')
const encyActive = ref(null)
const encyCompare = ref([])       // 已选对比的 class 列表（最多 4 种）
const encyCompareData = ref(null)

const encyFiltered = computed(() => {
  const q = encyQ.value.trim().toLowerCase()
  return encyList.value.filter((f) => {
    if (encyCategory.value && f.category !== encyCategory.value) return false
    if (encySeason.value && !f.seasons.includes(encySeason.value)) return false
    if (q) {
      const hay = `${f.name_cn} ${f.scientific_name} ${f.family} ${f.flower_language || ''}`.toLowerCase()
      if (!hay.includes(q)) return false
    }
    return true
  })
})

const encyCompareNames = computed(() => {
  const m = {}
  for (const f of encyList.value) m[f.class] = f.name_cn
  return m
})

const compareRows = [
  { key: 'scientific_name', label: '学名' },
  { key: 'family', label: '科' },
  { key: 'genus', label: '属' },
  { key: 'category', label: '分类' },
  { key: 'blooming', label: '花期' },
  { key: 'seasons', label: '季节' },
  { key: 'origin', label: '产地' },
  { key: 'flower_language', label: '花语' },
  { key: 'toxicity', label: '毒性' },
  { key: 'description', label: '形态特征' },
  { key: 'contrast', label: '区分要点' }
]

const loadEncy = async () => {
  try {
    const { data } = await api.get('/encyclopedia')
    encyList.value = data.items
    encyCategories.value = data.categories
  } catch (e) {
    console.error('获取花卉百科失败:', e)
  }
}

const selectEncy = async (cls) => {
  try {
    const { data } = await api.get(`/encyclopedia/${cls}`)
    encyActive.value = data
  } catch (e) {
    console.error('获取百科详情失败:', e)
  }
}

const toggleCompare = (cls) => {
  const i = encyCompare.value.indexOf(cls)
  if (i >= 0) {
    encyCompare.value.splice(i, 1)
    encyCompareData.value = null
  } else {
    if (encyCompare.value.length >= 4) {
      error.value = '最多同时对比 4 种花卉'
      return
    }
    encyCompare.value.push(cls)
  }
}

const clearCompare = () => {
  encyCompare.value = []
  encyCompareData.value = null
}

const doCompare = async () => {
  if (encyCompare.value.length < 2) return
  try {
    const { data } = await api.get('/encyclopedia/compare', {
      params: { classes: encyCompare.value.join(',') }
    })
    encyCompareData.value = data
  } catch (e) {
    error.value = e.response?.data?.detail || '对比失败'
  }
}

/** 花园助手：病害诊断 + 花期预测 + 地区推荐 */
const diseaseList = ref([])
const diseaseTags = ref([])
const diseaseTag = ref('')

const diseaseFiltered = computed(() => {
  if (!diseaseTag.value) return diseaseList.value
  return diseaseList.value.filter((d) => d.tags.includes(diseaseTag.value))
})

const loadDiseases = async () => {
  try {
    const { data } = await api.get('/diseases')
    diseaseList.value = data.items
    diseaseTags.value = data.tags
  } catch (e) {
    console.error('获取病害库失败:', e)
  }
}

const bloomCls = ref('rose')
const bloomRegions = ref([])
const bloomRegion = ref('华东')
const bloomResult = ref(null)

const doBloom = async () => {
  try {
    const { data } = await api.get('/bloom', {
      params: { cls: bloomCls.value, region: bloomRegion.value }
    })
    bloomResult.value = data
    bloomRegions.value = data.regions
  } catch (e) {
    console.error('花期预测失败:', e)
  }
}

const regionList = ref([])
const region = ref('华东')
const regionData = computed(() => regionList.value.find((r) => r.name === region.value) || null)

const loadRegions = async () => {
  try {
    const { data } = await api.get('/regions')
    regionList.value = data.regions
  } catch (e) {
    console.error('获取地区推荐失败:', e)
  }
}

/** 地区推荐里的花名 → 切到百科标签页打开详情并滚动到详情面板 */
const openEncy = async (cls) => {
  nav.value = 'ency'
  await selectEncy(cls)
  setTimeout(() => {
    document.querySelector('.ency-detail')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, 150)
}

/** 识别结果 → canvas 绘制分享卡片 → 下载 PNG */
const shareCard = () => {
  const r = result.value
  if (!r) return
  const W = 640
  const H = 840
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')
  // 花卉主题渐变背景（浅粉 → 奶油 → 浅绿）
  const bg = ctx.createLinearGradient(0, 0, 0, H)
  bg.addColorStop(0, '#fdeef4')
  bg.addColorStop(0.55, '#fdf6f1')
  bg.addColorStop(1, '#f2f9f5')
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, W, H)
  // 角落小花装饰
  const drawFlower = (x, y, rad, petal, center) => {
    ctx.fillStyle = petal
    for (let i = 0; i < 5; i++) {
      const a = (Math.PI * 2 * i) / 5 - Math.PI / 2
      ctx.beginPath()
      ctx.arc(x + Math.cos(a) * rad * 0.85, y + Math.sin(a) * rad * 0.85, rad * 0.6, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.fillStyle = center
    ctx.beginPath()
    ctx.arc(x, y, rad * 0.4, 0, Math.PI * 2)
    ctx.fill()
  }
  drawFlower(W - 70, 85, 30, 'rgba(232, 120, 158, 0.55)', 'rgba(242, 182, 76, 0.7)')
  drawFlower(W - 85, H - 95, 26, 'rgba(212, 83, 127, 0.45)', 'rgba(242, 182, 76, 0.6)')
  drawFlower(65, H - 75, 24, 'rgba(62, 142, 95, 0.4)', 'rgba(242, 182, 76, 0.55)')
  drawFlower(W - 60, 420, 15, 'rgba(232, 120, 158, 0.4)', 'rgba(242, 182, 76, 0.5)')
  // 顶部玫瑰粉主题条
  const top = ctx.createLinearGradient(0, 0, W, 0)
  top.addColorStop(0, '#e8789e')
  top.addColorStop(1, '#d4537f')
  ctx.fillStyle = top
  ctx.fillRect(0, 0, W, 8)
  ctx.fillStyle = '#b2385f'
  ctx.font = 'bold 30px "Microsoft YaHei", sans-serif'
  ctx.fillText('花卉识别结果', 40, 70)
  ctx.fillStyle = '#d4537f'
  ctx.font = 'bold 64px "Microsoft YaHei", sans-serif'
  ctx.fillText(r.name_cn, 40, 150)
  ctx.fillStyle = '#a08d80'
  ctx.font = 'italic 22px "Microsoft YaHei", sans-serif'
  ctx.fillText(r.scientific_name || r.class, 40, 190)
  ctx.fillStyle = '#5a4a42'
  ctx.font = '24px "Microsoft YaHei", sans-serif'
  ctx.fillText(`置信度：${(r.confidence * 100).toFixed(2)}%`, 40, 250)
  ctx.fillText(`识别时间：${new Date().toLocaleString('zh-CN')}`, 40, 290)
  const finish = () => {
    ctx.fillStyle = '#a08d80'
    ctx.font = '18px "Microsoft YaHei", sans-serif'
    ctx.fillText('—— 由「花卉识别系统」生成 ——', 40, H - 30)
    const a = document.createElement('a')
    a.href = canvas.toDataURL('image/png')
    a.download = `花卉识别_${r.name_cn}_${r.record_id || Date.now()}.png`
    document.body.appendChild(a)
    a.click()
    a.remove()
  }
  if (r.image_url) {
    const img = new Image()
    img.onload = () => {
      const maxW = W - 80
      const maxH = 420
      const scale = Math.min(maxW / img.width, maxH / img.height)
      const dw = img.width * scale
      const dh = img.height * scale
      ctx.drawImage(img, (W - dw) / 2, 320, dw, dh)
      finish()
    }
    img.onerror = finish
    img.src = r.image_url
  } else {
    finish()
  }
}

const loadAll = () => {
  checkHealth()
  loadRecords()
  loadStats()
  loadUsers()
  loadFlowers()
  loadEncy()
  loadDiseases()
  doBloom()
  loadRegions()
}

const refresh = () => loadAll()

const useFile = (f) => {
  if (!f) return
  if (!f.type.startsWith('image/')) {
    error.value = '请选择图片文件（jpg / png）'
    return
  }
  error.value = ''
  result.value = null
  batchResults.value = []
  file.value = f
  files.value = [f]
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = URL.createObjectURL(f)
}

/** 多选：1 张走单张流程，多张走批量流程（最多 10 张） */
const useFiles = (list) => {
  const picked = Array.from(list || []).filter((f) => f && f.type.startsWith('image/'))
  if (!picked.length) {
    error.value = '请选择图片文件（jpg / png）'
    return
  }
  if (picked.length > 10) {
    error.value = '一次最多 10 张，已取前 10 张'
    picked.length = 10
  }
  if (picked.length === 1) {
    useFile(picked[0])
    return
  }
  error.value = ''
  result.value = null
  batchResults.value = []
  file.value = null
  files.value = picked
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = ''
  if (fileInput.value) fileInput.value.value = ''
}

const onSelect = (event) => useFiles(event.target.files)

const onDrop = (event) => {
  dragOver.value = false
  useFiles(event.dataTransfer.files)
}

/** 上传识别：单张走 /predict，多张走 /predict/batch */
const predict = async () => {
  if (!files.value.length) return
  loading.value = true
  error.value = ''
  try {
    if (files.value.length === 1) {
      const form = new FormData()
      form.append('file', files.value[0])
      const { data } = await api.post('/predict', form)
      result.value = data
      batchResults.value = []
      selectFlower(data.class)   // 识别完自动展开这种花的资料
    } else {
      const form = new FormData()
      files.value.forEach((f) => form.append('files', f))
      const { data } = await api.post('/predict/batch', form)
      batchResults.value = data.items
      result.value = null
    }
    await Promise.all([loadRecords(), loadStats(), loadUsers()])
  } catch (e) {
    console.error('识别失败:', e)
    error.value = e.response?.data?.detail || '识别失败，请检查后端服务'
  } finally {
    loading.value = false
  }
}

const reset = () => {
  file.value = null
  files.value = []
  result.value = null
  batchResults.value = []
  error.value = ''
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = ''
  if (fileInput.value) fileInput.value.value = ''
}

const removeRecord = async (record) => {
  if (!confirm(`确定删除 #${record.id} 这条记录吗？`)) return
  try {
    await api.delete(`/records/${record.id}`)
    await Promise.all([loadRecords(), loadStats(), loadUsers()])
  } catch (e) {
    console.error('删除失败:', e)
    error.value = e.response?.data?.detail || '删除失败，请检查后端服务'
  }
}

// ===== 批量删除 / 清空记录 =====
const allSelected = computed(
  () => records.value.length > 0 && records.value.every((r) => selectedIds.value.includes(r.id))
)

const toggleSelect = (id) => {
  const idx = selectedIds.value.indexOf(id)
  if (idx >= 0) selectedIds.value.splice(idx, 1)
  else selectedIds.value.push(id)
}

const toggleAll = () => {
  selectedIds.value = allSelected.value ? [] : records.value.map((r) => r.id)
}

const batchDelete = async () => {
  if (!selectedIds.value.length) return
  if (!confirm(`确定删除选中的 ${selectedIds.value.length} 条记录吗？`)) return
  try {
    const { data } = await api.post('/records/batch-delete', { ids: selectedIds.value })
    selectedIds.value = []
    if (data.deleted < data.requested) {
      alert(`已删除 ${data.deleted} 条（有 ${data.requested - data.deleted} 条不属于你，已跳过）`)
    }
    await Promise.all([loadRecords(), loadStats(), loadUsers()])
  } catch (e) {
    error.value = e.response?.data?.detail || '批量删除失败'
  }
}

const clearAll = async () => {
  const tip = isAdmin.value
    ? '确定清空全部识别记录吗？清空后记录编号将从 1 重新开始，此操作不可恢复！'
    : '确定清空你自己的全部识别记录吗？此操作不可恢复！'
  if (!confirm(tip)) return
  try {
    await api.post('/records/clear')
    selectedIds.value = []
    await Promise.all([loadRecords(), loadStats(), loadUsers()])
  } catch (e) {
    error.value = e.response?.data?.detail || '清空失败'
  }
}

/** 导出 CSV：带令牌请求，拿到 blob 后触发下载 */
const exportCsv = async () => {
  try {
    const params = {}
    if (cls.value) params.cls = cls.value
    const { data } = await api.get('/records/export', { params, responseType: 'blob' })
    const url = URL.createObjectURL(new Blob([data], { type: 'text/csv;charset=utf-8' }))
    const a = document.createElement('a')
    a.href = url
    a.download = `花卉识别记录_${new Date().toISOString().slice(0, 10)}.csv`
    document.body.appendChild(a)
    a.click()
    a.remove()
    URL.revokeObjectURL(url)
  } catch (e) {
    console.error('导出失败:', e)
    error.value = '导出失败，请检查后端服务'
  }
}

// ===== 修改密码 =====
const changePassword = async () => {
  pwdError.value = ''
  pwdMessage.value = ''
  if (pwd.new_password !== pwd.confirm) {
    pwdError.value = '两次输入的新密码不一致'
    return
  }
  pwdBusy.value = true
  try {
    const { data } = await api.post('/auth/password', {
      old_password: pwd.old_password,
      new_password: pwd.new_password
    })
    pwdMessage.value = data.message
    pwd.old_password = ''
    pwd.new_password = ''
    pwd.confirm = ''
    setTimeout(() => logout(), 1200)
  } catch (e) {
    pwdError.value = e.response?.data?.detail || '修改密码失败'
  } finally {
    pwdBusy.value = false
  }
}

// ===== 管理端：用户管理 =====
const createUser = async () => {
  userError.value = ''
  userBusy.value = true
  try {
    await api.post('/admin/users', {
      username: newUser.username,
      password: newUser.password,
      role: newUser.role
    })
    newUser.username = ''
    newUser.password = ''
    newUser.role = 'user'
    await loadUsers()
  } catch (e) {
    userError.value = e.response?.data?.detail || '新增用户失败'
  } finally {
    userBusy.value = false
  }
}

const removeUser = async (u) => {
  if (u.id === user.value.id) return
  if (!confirm(`确定删除用户「${u.username}」吗？`)) return
  userError.value = ''
  try {
    await api.delete(`/admin/users/${u.id}`)
    await loadUsers()
  } catch (e) {
    userError.value = e.response?.data?.detail || '删除用户失败'
  }
}

// ===== 启动 =====
onMounted(async () => {
  if (token.value) {
    try {
      const { data } = await api.get('/auth/me')
      user.value = data
      localStorage.setItem(USER_KEY, JSON.stringify(data))
    } catch (e) {
      // 令牌失效，interceptor 已清理登录态
    }
  }
  if (user.value) await loadAll()
})
onBeforeUnmount(stopCamera)
</script>
