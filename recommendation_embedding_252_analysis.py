import pandas as pd
import numpy as np
from urllib import request
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from collections import Counter
import seaborn as sns

# 设置中文字体和图形样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

print("🚀 开始音乐数据聚类分析...")

# 1. 加载数据
print("📥 加载播放列表数据...")
data = request.urlopen('https://storage.googleapis.com/maps-premium/dataset/yes_complete/train.txt')
lines = data.read().decode("utf-8").split('\n')[2:]
playlists = [s.rstrip().split() for s in lines if len(s.split()) > 1]

# 加载歌曲元数据
songs_file = request.urlopen('https://storage.googleapis.com/maps-premium/dataset/yes_complete/song_hash.txt')
songs_file = songs_file.read().decode("utf-8").split('\n')
songs = [s.rstrip().split('\t') for s in songs_file]
songs_df = pd.DataFrame(data=songs, columns=['id', 'title', 'artist'])
songs_df = songs_df.set_index('id')

print(f"✅ 加载完成: {len(playlists)} 个播放列表, {len(songs_df)} 首歌曲")

# 2. 训练 Word2Vec 模型
print("🤖 训练 Word2Vec 模型...")
model = Word2Vec(
    playlists,
    vector_size=64,  # 增加维度以获得更好的表示
    window=15,
    negative=25,
    min_count=2,  # 忽略只出现一次的歌曲
    workers=4,
    epochs=20,
    sg=1  # 使用 Skip-gram
)

print(f"✅ 模型训练完成，词汇表大小: {len(model.wv.key_to_index)}")

# 3. 准备聚类数据
print("🔍 准备聚类分析...")
# 获取所有歌曲向量和ID
all_song_ids = list(model.wv.key_to_index.keys())
all_vectors = np.array([model.wv[song_id] for song_id in all_song_ids])

print(f"📊 用于聚类的数据: {len(all_vectors)} 首歌曲，向量维度: {all_vectors.shape[1]}")

# 4. 使用肘部法则确定最佳聚类数量
print("📈 寻找最佳聚类数量...")
inertia = []
k_range = range(5, 16)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(all_vectors)
    inertia.append(kmeans.inertia_)

# 绘制肘部法则图
plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia, 'bo-')
#plt.xlabel('聚类数量 (k)')
#plt.ylabel('误差平方和')
#plt.title('肘部法则 - 寻找最佳聚类数量')
plt.xlabel('# of clusters (k)')
plt.ylabel('sse')
plt.title('Elbow method')
plt.grid(True)
plt.savefig('elbow_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# 选择最佳k值（这里选择8作为示例）
optimal_k = 8
print(f"🎯 选择聚类数量: {optimal_k}")

# 5. 执行聚类
print("🔄 执行K-means聚类...")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(all_vectors)

# 6. 降维可视化
print("🎨 创建可视化...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
vectors_2d = tsne.fit_transform(all_vectors)

# 7. 分析每个聚类
print("📋 分析每个聚类的特征...")


def analyze_cluster(cluster_id, song_ids, songs_df, top_artists=8, top_titles=5):
    """分析单个聚类的特征"""
    cluster_artists = []
    cluster_titles = []

    for song_id in song_ids:
        if song_id in songs_df.index:
            artist = songs_df.loc[song_id]['artist']
            title = songs_df.loc[song_id]['title']
            cluster_artists.append(artist)
            cluster_titles.append(title)

    # 统计艺术家和标题
    artist_counts = Counter(cluster_artists).most_common(top_artists)
    title_samples = cluster_titles[:top_titles]

    # 推断音乐风格
    style = infer_music_style(artist_counts, title_samples)

    return {
        'cluster_id': cluster_id,
        'song_count': len(song_ids),
        'top_artists': artist_counts,
        'sample_titles': title_samples,
        'inferred_style': style
    }


def infer_music_style(artist_counts, titles):
    """基于艺术家和歌曲标题推断音乐风格"""
    artists_str = ' '.join([artist for artist, _ in artist_counts])
    titles_str = ' '.join(titles).lower()

    # 风格推断规则
    style_rules = [
        ('metallica|iron maiden|led zeppelin|black sabbath|slayer', '重金属/经典摇滚'),
        ('michael jackson|madonna|whitney houston|prince|britney spears', '流行音乐'),
        ('beethoven|mozart|bach|chopin|tchaikovsky', '古典音乐'),
        ('eminem|jay-z|kanye west|drake|snoop dogg', '嘻哈/Rap'),
        ('taylor swift|katy perry|ariana grande|ed sheeran|bruno mars', '现代流行'),
        ('bob dylan|johnny cash|willie nelson|hank williams', '乡村/民谣'),
        ('david bowie|queen|the beatles|the rolling stones', '经典摇滚'),
        ('beyonce|rihanna|alicia keys|mariah carey', 'R&B/灵魂乐'),
        ('daft punk|the chemical brothers|deadmau5|skrillex', '电子音乐'),
        ('nirvana|pearl jam|soundgarden|alice in chains', '垃圾摇滚'),
    ]

    for pattern, style in style_rules:
        if any(pattern in artist.lower() for artist, _ in artist_counts):
            return style

    # 基于标题关键词的备用推断
    title_keywords = {
        'rock': '摇滚乐',
        'blues': '蓝调',
        'jazz': '爵士乐',
        'love': '情歌',
        'dance': '舞曲',
        'blue': '蓝调',
        'heart': '情歌',
        'baby': '流行情歌'
    }

    for keyword, style in title_keywords.items():
        if keyword in titles_str:
            return style

    return '混合风格'


# 分析所有聚类
cluster_analyses = []
for cluster_id in range(optimal_k):
    cluster_song_ids = [all_song_ids[i] for i in range(len(all_song_ids)) if cluster_labels[i] == cluster_id]
    analysis = analyze_cluster(cluster_id, cluster_song_ids, songs_df)
    cluster_analyses.append(analysis)

# 8. 创建可视化图表
print("📊 生成分析报告...")

# 创建主可视化图
plt.figure(figsize=(16, 12))

# 子图1: 聚类散点图
plt.subplot(2, 2, 1)
colors = plt.cm.Set3(np.linspace(0, 1, optimal_k))
for cluster_id in range(optimal_k):
    mask = cluster_labels == cluster_id
    plt.scatter(vectors_2d[mask, 0], vectors_2d[mask, 1],
                c=[colors[cluster_id]], label=f'Cluster {cluster_id}',
                alpha=0.7, s=30)
#plt.title('歌曲向量聚类可视化 (t-SNE)')
#plt.xlabel('t-SNE 维度 1')
#plt.ylabel('t-SNE 维度 2')
plt.title('(t-SNE)')
plt.xlabel('t-SNE 1')
plt.ylabel('t-SNE 2')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

# 子图2: 聚类大小分布
plt.subplot(2, 2, 2)
cluster_sizes = [analysis['song_count'] for analysis in cluster_analyses]
cluster_names = [f"Cluster {i}\n({analysis['inferred_style']})"
                 for i, analysis in enumerate(cluster_analyses)]
plt.pie(cluster_sizes, labels=cluster_names, autopct='%1.1f%%', startangle=90)
#plt.title('各聚类歌曲数量分布')
plt.title('# of songs for each cluster')

# 子图3: 聚类分析表格
plt.subplot(2, 2, 3)
plt.axis('off')
cluster_info = []
for analysis in cluster_analyses:
    top_artist = analysis['top_artists'][0][0] if analysis['top_artists'] else '未知'
    cluster_info.append([
        analysis['cluster_id'],
        analysis['song_count'],
        analysis['inferred_style'],
        top_artist[:20] + '...' if len(top_artist) > 20 else top_artist
    ])

# 创建表格
table = plt.table(cellText=cluster_info,
                  #colLabels=['聚类ID', '歌曲数', '推断风格', '代表艺术家'],
                  colLabels=['ID', '#ofsongs', 'style', 'artist'],
                  cellLoc='center',
                  loc='center',
                  bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)
#plt.title('聚类摘要信息')
plt.title('abstract info')

# 子图4: 艺术家热度图
plt.subplot(2, 2, 4)
# 找出跨多个聚类的主要艺术家
all_artists = []
for analysis in cluster_analyses:
    for artist, count in analysis['top_artists'][:3]:
        all_artists.append(artist)

artist_cross_cluster = Counter(all_artists).most_common(10)
artists = [artist for artist, _ in artist_cross_cluster]
counts = [count for _, count in artist_cross_cluster]

plt.barh(range(len(artists)), counts)
plt.yticks(range(len(artists)), [artist[:15] + '...' if len(artist) > 15 else artist for artist in artists])
#plt.xlabel('出现的聚类数量')
#plt.title('跨多个聚类的主要艺术家')
plt.xlabel('occur #of clusters')
plt.title('artist cross clusters')
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig('music_cluster_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 9. 打印详细分析报告
print("\n" + "=" * 80)
print("🎵 音乐聚类分析完整报告")
print("=" * 80)

for analysis in cluster_analyses:
    print(f"\n🔹 聚类 {analysis['cluster_id']}: {analysis['inferred_style']}")
    print(f"   歌曲数量: {analysis['song_count']}")
    print(f"   主要艺术家:")
    for artist, count in analysis['top_artists']:
        print(f"     - {artist} ({count}首)")
    print(f"   歌曲示例: {', '.join(analysis['sample_titles'][:3])}")

# 10. 保存聚类结果
print("\n💾 保存聚类结果...")
cluster_results = []
for i, song_id in enumerate(all_song_ids):
    cluster_results.append({
        'song_id': song_id,
        'cluster': cluster_labels[i],
        'title': songs_df.loc[song_id]['title'] if song_id in songs_df.index else '未知',
        'artist': songs_df.loc[song_id]['artist'] if song_id in songs_df.index else '未知'
    })

cluster_df = pd.DataFrame(cluster_results)
cluster_df.to_csv('song_clusters.csv', index=False, encoding='utf-8-sig')

print("✅ 分析完成！")
print("📁 生成的文件:")
print("   - music_cluster_analysis.png (可视化图表)")
print("   - elbow_plot.png (肘部法则图)")
print("   - song_clusters.csv (详细聚类结果)")

# 11. 示例：查找特定歌曲的聚类信息
print("\n🎯 示例查询:")
test_songs = ['2172', '3822']  # Metallica 和 Michael Jackson
for song_id in test_songs:
    if song_id in model.wv:
        cluster_id = cluster_labels[all_song_ids.index(song_id)]
        song_info = songs_df.loc[song_id]
        cluster_analysis = cluster_analyses[cluster_id]

        print(f"\n🎵 歌曲: {song_info['title']} - {song_info['artist']}")
        print(f"   所属聚类: {cluster_id} ({cluster_analysis['inferred_style']})")
        print(f"   同聚类艺术家: {', '.join([artist for artist, _ in cluster_analysis['top_artists'][:3]])}")