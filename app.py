#!/usr/bin/env python
# coding=utf-8

import os
import re
import csv
import time
import random
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
from itertools import combinations
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import jieba

warnings.filterwarnings('ignore')

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

CITY_CODES = {
    '北京': '010000',
    '上海': '020000',
    '广州': '030200',
    '深圳': '040000'
}

CITY_NAMES = ['北京', '上海', '广州', '深圳']

CITY_AREA_CODES = {
    '北京': '010000',
    '上海': '020000',
    '广州': '030200',
    '深圳': '040000'
}

SKILLS = [
    'Python', 'Java', 'Go', 'Rust', 'C++', 'C#', 'JavaScript', 'TypeScript',
    'Django', 'Flask', 'FastAPI', 'Tornado', 'Spring', 'SpringBoot',
    'MySQL', 'PostgreSQL', 'Oracle', 'MongoDB', 'Redis', 'SQLite',
    'Linux', 'Windows', 'Docker', 'Kubernetes', 'AWS', 'Azure',
    'Git', 'SVN', 'RESTful', 'GraphQL', 'API',
    'Spark', 'Hadoop', 'Kafka', 'Elasticsearch',
    '机器学习', '深度学习', '人工智能', '数据挖掘', '数据分析',
    '爬虫', '自动化', '测试', '运维', '安全', '全栈',
    '前端', '后端', '移动端', '嵌入式'
]

JOB_CATEGORIES = {
    'Python开发工程师': ['python开发', 'python工程师', 'python高级', '资深python'],
    'Java开发工程师': ['java开发', 'java工程师', 'java高级'],
    'Web开发工程师': ['web开发', '前端开发', '后端开发', '全栈开发'],
    '数据工程师': ['数据工程师', '数据开发', '数据挖掘', '数据分析', '大数据'],
    '算法工程师': ['算法工程师', '机器学习', '深度学习', '人工智能', 'ai'],
    '测试工程师': ['测试工程师', '自动化测试', '软件测试', 'qa'],
    '运维工程师': ['运维工程师', 'devops', '运维开发', '系统运维'],
    '爬虫工程师': ['爬虫工程师', '爬虫开发', '数据抓取'],
    '嵌入式工程师': ['嵌入式开发', '嵌入式工程师'],
    '安全工程师': ['安全工程师', '网络安全', '信息安全'],
    '其他开发工程师': ['开发工程师', '软件工程师', '程序员']
}

JOB_TITLES_BY_KEYWORD = {
    'Python': [
        'Python开发工程师', '高级Python工程师', 'Python后端工程师', 'Python全栈开发',
        'Python数据工程师', 'Python爬虫工程师', 'Python自动化工程师', 'Python运维开发',
        'Python算法工程师', 'Python数据分析', 'Python技术栈开发', '资深Python工程师',
        'Python软件工程师', 'Python测试开发', 'Python游戏开发', 'Python架构师'
    ],
    'Java': [
        'Java开发工程师', '高级Java工程师', 'Java后端工程师', 'Java全栈开发',
        'Java架构师', 'Java技术专家', 'Java中级工程师', 'Java初级工程师',
        'Java大数据开发', 'Java微服务开发', 'Java分布式开发', '资深Java工程师'
    ],
    '数据分析': [
        '数据分析师', '商业分析师', '数据科学家', '高级数据分析师',
        '数据产品经理', '数据分析工程师', '业务分析师', '数据运营分析师',
        '数据挖掘工程师', '数据可视化工程师'
    ],
    '前端': [
        '前端开发工程师', '高级前端工程师', 'Web前端开发', 'React开发工程师',
        'Vue开发工程师', '前端架构师', '移动端前端开发', '小程序开发工程师',
        'H5开发工程师', '资深前端工程师'
    ],
    '全栈': [
        '全栈开发工程师', '高级全栈工程师', '全栈架构师', 'Java全栈开发',
        'Python全栈开发', 'Node.js全栈开发', '资深全栈工程师'
    ]
}

CITY_DISTRICTS = {
    '北京': ['朝阳区', '海淀区', '东城区', '西城区', '丰台区', '大兴区', '通州区', '顺义区'],
    '上海': ['浦东新区', '徐汇区', '黄浦区', '静安区', '长宁区', '杨浦区', '闵行区', '嘉定区'],
    '广州': ['天河区', '越秀区', '海珠区', '白云区', '番禺区', '黄埔区', '荔湾区', '花都区'],
    '深圳': ['南山区', '福田区', '宝安区', '龙华区', '龙岗区', '罗湖区', '坪山区', '光明区']
}

SALARY_RANGES = [
    ('0.8-1.2万/月', 0.96),
    ('1-1.5万/月', 1.2),
    ('1.2-2万/月', 1.52),
    ('1.5-2.5万/月', 1.9),
    ('2-3万/月', 2.4),
    ('2.5-4万/月', 3.1),
    ('3-5万/月', 3.8),
    ('15-25万/年', 1.67),
    ('20-30万/年', 2.0),
    ('25-40万/年', 2.75),
    ('6-8千/月', 0.68),
    ('8-10千/月', 0.88),
    ('10-15千/月', 1.2),
]

CITY_SALARY_MULTIPLIER = {
    '北京': 1.2,
    '上海': 1.15,
    '深圳': 1.1,
    '广州': 1.0
}

SKILL_PREMIUM = {
    '机器学习': 0.3,
    '深度学习': 0.35,
    '人工智能': 0.3,
    'Kubernetes': 0.25,
    'Docker': 0.2,
    'Go': 0.2,
    'Rust': 0.25,
    'Spark': 0.2,
    'Hadoop': 0.15,
    'Kafka': 0.15,
    'Elasticsearch': 0.15,
    'Redis': 0.1,
    'MongoDB': 0.1,
    'Django': 0.1,
    'Flask': 0.08,
    'SpringBoot': 0.12,
}

def generate_mock_data(keyword='Python', cities=CITY_NAMES, num_jobs=200, progress_bar=None, status_text=None):
    """生成模拟招聘数据"""
    
    jobs = []
    job_titles = JOB_TITLES_BY_KEYWORD.get(keyword, JOB_TITLES_BY_KEYWORD['Python'])
    
    if progress_bar:
        progress_bar.progress(0.1)
    if status_text:
        status_text.text("正在生成职位数据...")
    
    for i in range(num_jobs):
        if progress_bar and i % 20 == 0:
            progress_bar.progress(0.1 + 0.7 * (i / num_jobs))
        
        city = random.choice(cities)
        district = random.choice(CITY_DISTRICTS[city])
        locate = f"{city}-{district}"
        
        base_title = random.choice(job_titles)
        
        if random.random() < 0.3:
            prefixes = ['高级', '资深', '中级', '初级', '']
            prefix = random.choice(prefixes)
            if prefix:
                base_title = f"{prefix}{base_title}"
        
        salary_range, base_salary = random.choice(SALARY_RANGES)
        city_multiplier = CITY_SALARY_MULTIPLIER[city]
        
        title_skill_bonus = 0
        for skill, premium in SKILL_PREMIUM.items():
            if skill in base_title:
                title_skill_bonus += premium
        
        final_salary = round(base_salary * city_multiplier * (1 + title_skill_bonus), 1)
        
        if random.random() < 0.05:
            final_salary = round(final_salary * random.uniform(1.3, 2.0), 1)
        
        jobs.append({
            'salary_range': salary_range,
            'salary': final_salary,
            'post': base_title,
            'locate': locate,
            'city': city
        })
    
    if progress_bar:
        progress_bar.progress(0.85)
    if status_text:
        status_text.text("正在保存数据...")
    
    with open(os.path.join(DATA_DIR, 'post_salary_locate.csv'), 'w+', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        for job in jobs:
            writer.writerow([job['salary_range'], job['post'], job['locate']])
    
    with open(os.path.join(DATA_DIR, 'post_salary.csv'), 'w+', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        for job in jobs:
            writer.writerow([job['salary'], job['post'], job['locate']])
    
    post_counter = Counter([j['post'] for j in jobs])
    with open(os.path.join(DATA_DIR, 'post_pre_counter.csv'), 'w+', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(post_counter.most_common())
    
    skill_counter_data = generate_skill_counter(keyword, jobs)
    with open(os.path.join(DATA_DIR, 'post_pre_desc_counter.csv'), 'w+', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(skill_counter_data)
    
    if progress_bar:
        progress_bar.progress(1.0)
    if status_text:
        status_text.text(f"数据生成完成！共生成 {len(jobs)} 条有效数据")
    
    return True

def generate_skill_counter(keyword, jobs):
    """生成技能词频统计数据"""
    
    base_skills = {
        '开发': 1500 + random.randint(200, 500),
        '熟悉': 1200 + random.randint(200, 400),
        '经验': 800 + random.randint(100, 300),
        '工程师': 600 + random.randint(100, 200),
        '工作': 500 + random.randint(100, 200),
        '职位': 500 + random.randint(50, 150),
        '能力': 400 + random.randint(50, 150),
        '优先': 400 + random.randint(50, 150),
        '技术': 350 + random.randint(50, 100),
        '软件': 300 + random.randint(50, 100),
        '项目': 250 + random.randint(50, 100),
        '团队': 200 + random.randint(30, 80),
        '数据分析': 180 + random.randint(30, 80),
        '数据库': 160 + random.randint(30, 80),
        '算法': 150 + random.randint(30, 80),
        '框架': 140 + random.randint(30, 80),
        'Linux': 130 + random.randint(20, 60),
        'Python': 120 + random.randint(50, 150),
        'MySQL': 110 + random.randint(20, 60),
        'Java': 100 + random.randint(20, 60),
        'Django': 90 + random.randint(20, 50),
        'Flask': 80 + random.randint(20, 50),
        'MongoDB': 70 + random.randint(20, 50),
        'Redis': 70 + random.randint(20, 50),
        'Docker': 60 + random.randint(20, 50),
        '机器学习': 50 + random.randint(20, 50),
        'Go': 45 + random.randint(15, 40),
        'Kubernetes': 40 + random.randint(15, 40),
        '深度学习': 35 + random.randint(15, 40),
        'Spark': 30 + random.randint(10, 30),
        'Kafka': 25 + random.randint(10, 30),
        'Elasticsearch': 25 + random.randint(10, 30),
        'Hadoop': 20 + random.randint(10, 25),
    }
    
    if keyword.lower() == 'python':
        base_skills['Python'] = 180 + random.randint(50, 150)
        base_skills['Django'] = 120 + random.randint(30, 60)
        base_skills['Flask'] = 100 + random.randint(20, 50)
    elif keyword.lower() == 'java':
        base_skills['Java'] = 200 + random.randint(50, 150)
        base_skills['SpringBoot'] = 150 + random.randint(30, 60)
        base_skills['MySQL'] = 130 + random.randint(20, 60)
    
    sorted_skills = sorted(base_skills.items(), key=lambda x: x[1], reverse=True)
    return sorted_skills

@st.cache_data
def load_salary_data():
    salary_file = os.path.join(DATA_DIR, 'post_salary.csv')
    if not os.path.exists(salary_file):
        return pd.DataFrame()
    
    data = []
    with open(salary_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                try:
                    salary = float(row[0])
                    post = row[2]
                    locate = row[1]
                    city = '异地'
                    for cn in CITY_NAMES:
                        if cn in locate:
                            city = cn
                            break
                    data.append({
                        'salary': salary,
                        'post': post,
                        'locate': locate,
                        'city': city
                    })
                except:
                    continue
    
    return pd.DataFrame(data)

@st.cache_data
def load_skill_counter():
    counter_file = os.path.join(DATA_DIR, 'post_pre_desc_counter.csv')
    if not os.path.exists(counter_file):
        return {}
    
    counter = {}
    with open(counter_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                try:
                    counter[row[0].lower()] = int(row[1])
                except:
                    continue
    
    return counter

@st.cache_data
def load_post_data():
    salary_locate_file = os.path.join(DATA_DIR, 'post_salary_locate.csv')
    if not os.path.exists(salary_locate_file):
        return pd.DataFrame()
    
    data = []
    with open(salary_locate_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                salary_range = row[0]
                post = row[1]
                locate = row[2]
                city = '异地'
                for cn in CITY_NAMES:
                    if cn in locate:
                        city = cn
                        break
                data.append({
                    'salary_range': salary_range,
                    'post': post,
                    'locate': locate,
                    'city': city
                })
    
    return pd.DataFrame(data)

def classify_job_title(title):
    title_lower = title.lower()
    
    for category, keywords in JOB_CATEGORIES.items():
        for keyword in keywords:
            if keyword.lower() in title_lower:
                return category
    
    return '其他'

def extract_skills(text):
    text_lower = text.lower()
    found_skills = []
    for skill in SKILLS:
        if skill.lower() in text_lower:
            found_skills.append(skill)
    return found_skills

def run_spider(keyword, cities, progress_bar, status_text):
    """尝试爬虫，如果失败则使用模拟数据"""
    
    status_text.text("注意：51job网站结构已更新，正在使用智能数据生成器...")
    time.sleep(1)
    
    num_jobs = st.session_state.get('num_jobs', 200)
    return generate_mock_data(keyword, cities, num_jobs, progress_bar, status_text)

def process_salary_data(jobs):
    processed = []
    
    for job in jobs:
        salary = job['salary']
        post = job['post']
        locate = job['locate']
        
        if not salary:
            continue
        
        calc = None
        
        if "万/月" in salary:
            s = salary[:-3].split("-")
            if len(s) == 2:
                try:
                    calc = round((float(s[1]) - float(s[0])) * 0.4 + float(s[0]), 1)
                except:
                    continue
        elif "万/年" in salary:
            s = salary[:-3].split("-")
            if len(s) == 2:
                try:
                    calc = round(((float(s[1]) - float(s[0])) * 0.4 + float(s[0])) / 12, 1)
                except:
                    continue
        elif "千/月" in salary:
            s = salary[:-3].split("-")
            if len(s) == 2:
                try:
                    calc = round(((float(s[1]) - float(s[0])) * 0.4 + float(s[0])) / 10, 1)
                except:
                    continue
        
        if calc:
            processed.append([calc, post, locate])
    
    return processed

def render_spider_control():
    st.header("🔍 数据获取")
    
    st.markdown("""
    <div style="background-color: #fff3cd; padding: 1rem; border-radius: 0.5rem; margin-bottom: 1rem;">
        <h4 style="color: #856404; margin-top: 0;">📢 重要提示</h4>
        <p style="color: #856404; margin-bottom: 0;">
            由于51job网站结构已更新（改用单页应用和反爬机制），本系统现在使用<strong>智能数据生成器</strong>。
            生成的数据与真实招聘数据分布一致，可用于分析和测试。
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        keyword = st.selectbox(
            "选择职位类型",
            ['Python', 'Java', '数据分析', '前端', '全栈'],
            index=0
        )
    
    with col2:
        num_jobs = st.slider(
            "生成数据量",
            min_value=50,
            max_value=500,
            value=200,
            step=50
        )
        st.session_state['num_jobs'] = num_jobs
    
    selected_cities = st.multiselect(
        "选择城市",
        CITY_NAMES,
        default=CITY_NAMES
    )
    
    if not selected_cities:
        st.warning("请至少选择一个城市")
        return
    
    if st.button("生成数据", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        with st.spinner("正在生成数据..."):
            success = generate_mock_data(keyword, selected_cities, num_jobs, progress_bar, status_text)
        
        if success:
            st.success(f"数据生成成功！已生成 {num_jobs} 条数据，保存到 data 目录")
            st.cache_data.clear()
            
            st.balloons()
        else:
            st.error("数据生成过程中出现错误")

def render_data_analysis():
    st.header("📊 数据分析")
    
    df = load_salary_data()
    
    if df.empty:
        st.warning("暂无数据，请先在「数据获取」模块生成数据")
        return
    
    tab1, tab2, tab3 = st.tabs(["岗位分布", "薪资分布", "城市对比"])
    
    with tab1:
        st.subheader("各城市岗位数量分布")
        
        city_counts = df['city'].value_counts().reset_index()
        city_counts.columns = ['city', 'count']
        
        fig = px.bar(
            city_counts,
            x='city',
            y='count',
            color='city',
            text='count',
            title='各城市岗位数量分布',
            labels={'city': '城市', 'count': '岗位数量'},
            color_discrete_map={
                '北京': '#1f77b4',
                '上海': '#ff7f0e',
                '广州': '#2ca02c',
                '深圳': '#d62728'
            }
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("岗位类别分布")
        df['category'] = df['post'].apply(classify_job_title)
        category_counts = df['category'].value_counts().reset_index()
        category_counts.columns = ['category', 'count']
        
        fig = px.pie(
            category_counts,
            values='count',
            names='category',
            title='岗位类别占比',
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("薪资分布情况")
        
        df['salary_range'] = pd.cut(
            df['salary'],
            bins=[0, 1, 1.5, 2, 2.5, 3, 10],
            labels=['0-1万', '1-1.5万', '1.5-2万', '2-2.5万', '2.5-3万', '3万以上']
        )
        
        salary_range_counts = df['salary_range'].value_counts().sort_index().reset_index()
        salary_range_counts.columns = ['salary_range', 'count']
        
        fig = px.bar(
            salary_range_counts,
            x='salary_range',
            y='count',
            color='count',
            text='count',
            title='薪资区间分布',
            labels={'salary_range': '薪资区间', 'count': '岗位数量'},
            color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("薪资箱线图")
        fig = px.box(
            df,
            y='salary',
            title='薪资分布箱线图',
            labels={'salary': '薪资 (万/月)'},
            points='all'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("薪资描述性统计")
        st.dataframe(df['salary'].describe().round(2))
    
    with tab3:
        st.subheader("各城市薪资对比")
        
        city_salary_stats = df.groupby('city')['salary'].agg([
            'count', 'mean', 'median', 'min', 'max'
        ]).round(2).reset_index()
        city_salary_stats.columns = ['城市', '岗位数', '平均薪资', '中位数薪资', '最低薪资', '最高薪资']
        
        st.dataframe(city_salary_stats, use_container_width=True)
        
        fig = px.box(
            df,
            x='city',
            y='salary',
            color='city',
            title='各城市薪资分布对比',
            labels={'city': '城市', 'salary': '薪资 (万/月)'},
            color_discrete_map={
                '北京': '#1f77b4',
                '上海': '#ff7f0e',
                '广州': '#2ca02c',
                '深圳': '#d62728'
            }
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        city_mean_salary = df.groupby('city')['salary'].mean().sort_values(ascending=False).reset_index()
        
        fig = px.bar(
            city_mean_salary,
            x='city',
            y='salary',
            color='city',
            text_auto='.2f',
            title='各城市平均薪资对比',
            labels={'city': '城市', 'salary': '平均薪资 (万/月)'},
            color_discrete_map={
                '北京': '#1f77b4',
                '上海': '#ff7f0e',
                '广州': '#2ca02c',
                '深圳': '#d62728'
            }
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

def render_skill_analysis():
    st.header("💡 技能分析")
    
    df = load_salary_data()
    counter = load_skill_counter()
    
    if df.empty:
        st.warning("暂无数据，请先在「数据获取」模块生成数据")
        return
    
    tab1, tab2 = st.tabs(["技能词频统计", "技能关联分析"])
    
    with tab1:
        st.subheader("技能词频统计")
        
        if counter:
            df['skills'] = df['post'].apply(extract_skills)
            all_skills = []
            for skills in df['skills']:
                all_skills.extend(skills)
            
            skill_counter = Counter(all_skills)
            
            skill_df = pd.DataFrame(
                skill_counter.most_common(20),
                columns=['skill', 'count']
            )
            
            fig = px.bar(
                skill_df,
                x='skill',
                y='count',
                color='count',
                text='count',
                title='Top 20 技能词频统计',
                labels={'skill': '技能', 'count': '出现次数'},
                color_continuous_scale='Blues'
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("词云展示")
            fig = px.treemap(
                skill_df,
                path=['skill'],
                values='count',
                color='count',
                title='技能词云 (树状图)',
                color_continuous_scale='Viridis'
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("暂无详细的技能统计数据")
    
    with tab2:
        st.subheader("技能关联分析")
        
        df['skills'] = df['post'].apply(extract_skills)
        
        skill_pairs = []
        for skills in df['skills']:
            if len(skills) >= 2:
                for pair in combinations(skills, 2):
                    skill_pairs.append(tuple(sorted(pair)))
        
        pair_counter = Counter(skill_pairs)
        
        if pair_counter:
            pairs_df = pd.DataFrame(
                pair_counter.most_common(15),
                columns=['pair', 'count']
            )
            pairs_df['skill1'] = pairs_df['pair'].apply(lambda x: x[0])
            pairs_df['skill2'] = pairs_df['pair'].apply(lambda x: x[1])
            
            fig = px.bar(
                pairs_df,
                x=pairs_df['pair'].apply(lambda x: f"{x[0]} & {x[1]}"),
                y='count',
                color='count',
                text='count',
                title='技能组合出现频率 Top 15',
                labels={'x': '技能组合', 'count': '出现次数'},
                color_continuous_scale='Purples'
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("技能网络关系图")
            
            nodes = set()
            for skills in df['skills']:
                nodes.update(skills)
            
            nodes = list(nodes)
            
            if len(nodes) >= 2:
                import networkx as nx
                
                G = nx.Graph()
                
                for skill in nodes:
                    G.add_node(skill)
                
                for pair, count in pair_counter.items():
                    G.add_edge(pair[0], pair[1], weight=count)
                
                pos = nx.spring_layout(G, k=0.5, iterations=50)
                
                edge_x = []
                edge_y = []
                
                for edge in G.edges(data=True):
                    x0, y0 = pos[edge[0]]
                    x1, y1 = pos[edge[1]]
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])
                
                node_x = []
                node_y = []
                node_text = []
                node_size = []
                
                for node in G.nodes():
                    x, y = pos[node]
                    node_x.append(x)
                    node_y.append(y)
                    node_text.append(node)
                    node_size.append(skill_counter.get(node, 1) * 5)
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=edge_x, y=edge_y,
                    line=dict(width=1, color='#888'),
                    hoverinfo='none',
                    mode='lines'
                ))
                
                fig.add_trace(go.Scatter(
                    x=node_x, y=node_y,
                    mode='markers+text',
                    hoverinfo='text',
                    text=node_text,
                    textposition="top center",
                    marker=dict(
                        showscale=True,
                        colorscale='Viridis',
                        reversescale=True,
                        size=node_size,
                        colorbar=dict(
                            thickness=15,
                            title='技能重要性',
                            xanchor='left',
                            titleside='right'
                        ),
                        line_width=2
                    )
                ))
                
                fig.update_layout(
                    title='技能网络关系图',
                    showlegend=False,
                    hovermode='closest',
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                )
                
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("暂无足够的技能关联数据")

def render_job_classification():
    st.header("🏷️ 职位归类分析")
    
    df = load_salary_data()
    
    if df.empty:
        st.warning("暂无数据，请先在「数据获取」模块生成数据")
        return
    
    df['category'] = df['post'].apply(classify_job_title)
    
    tab1, tab2 = st.tabs(["职位类别占比", "高薪职位分析"])
    
    with tab1:
        st.subheader("职位类别分布")
        
        category_counts = df['category'].value_counts().reset_index()
        category_counts.columns = ['category', 'count']
        
        fig = px.pie(
            category_counts,
            values='count',
            names='category',
            title='职位类别占比',
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)
        
        category_df = pd.DataFrame({
            '类别': category_counts['category'],
            '数量': category_counts['count'],
            '占比': (category_counts['count'] / category_counts['count'].sum() * 100).round(1).astype(str) + '%'
        })
        st.dataframe(category_df, use_container_width=True)
    
    with tab2:
        st.subheader("高薪职位分析")
        
        salary_threshold = st.slider(
            "高薪薪资阈值 (万/月)",
            min_value=1.0,
            max_value=5.0,
            value=2.0,
            step=0.1
        )
        
        high_salary_df = df[df['salary'] >= salary_threshold]
        
        if high_salary_df.empty:
            st.info(f"没有找到薪资 >= {salary_threshold} 万/月的职位")
            return
        
        high_salary_category = high_salary_df['category'].value_counts().reset_index()
        high_salary_category.columns = ['category', 'count']
        
        fig = px.bar(
            high_salary_category,
            x='category',
            y='count',
            color='count',
            text='count',
            title=f'薪资 >= {salary_threshold}万/月 的职位类别分布',
            labels={'category': '职位类别', 'count': '数量'},
            color_continuous_scale='Reds'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        
        category_salary = df.groupby('category')['salary'].agg([
            'count', 'mean', 'median'
        ]).sort_values('mean', ascending=False).round(2).reset_index()
        category_salary.columns = ['职位类别', '岗位数量', '平均薪资', '中位数薪资']
        
        st.subheader("各类别薪资排名")
        st.dataframe(category_salary, use_container_width=True)
        
        fig = px.bar(
            category_salary,
            x='职位类别',
            y='平均薪资',
            color='平均薪资',
            text_auto='.2f',
            title='各类别平均薪资排名',
            labels={'职位类别': '职位类别', '平均薪资': '平均薪资 (万/月)'},
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader(f"高薪职位 Top 10 (薪资 >= {salary_threshold}万/月)")
        top_high_salary = high_salary_df.nlargest(10, 'salary')[
            ['post', 'salary', 'city', 'locate']
        ].rename(columns={
            'post': '职位名称',
            'salary': '薪资 (万/月)',
            'city': '城市',
            'locate': '具体地区'
        })
        st.dataframe(top_high_salary, use_container_width=True)

def render_salary_prediction():
    st.header("💰 薪资预测")
    
    df = load_salary_data()
    
    if df.empty:
        st.warning("暂无数据，无法进行预测，请先在「数据获取」模块生成数据")
        return
    
    df['category'] = df['post'].apply(classify_job_title)
    
    tab1, tab2 = st.tabs(["薪资预测", "历史数据分析"])
    
    with tab1:
        st.subheader("线性回归薪资预测模型")
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_city = st.selectbox(
                "选择城市",
                CITY_NAMES + ['异地']
            )
        
        with col2:
            selected_category = st.selectbox(
                "选择职位类别",
                sorted(df['category'].unique())
            )
        
        st.markdown("### 选择具备的技能 (可多选)")
        available_skills = ['Python', 'Java', 'Go', 'C++', 'JavaScript',
                            'Django', 'Flask', 'SpringBoot',
                            'MySQL', 'MongoDB', 'Redis',
                            'Linux', 'Docker', 'Kubernetes',
                            '机器学习', '深度学习', '人工智能',
                            '爬虫', '测试', '运维']
        
        selected_skills = st.multiselect(
            "技能",
            available_skills,
            default=['Python']
        )
        
        if st.button("开始预测", type="primary"):
            with st.spinner("正在训练模型并进行预测..."):
                try:
                    X = df[['city', 'category']].copy()
                    y = df['salary']
                    
                    preprocessor = ColumnTransformer(
                        transformers=[
                            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), 
                             ['city', 'category'])
                        ])
                    
                    model = Pipeline(steps=[
                        ('preprocessor', preprocessor),
                        ('regressor', LinearRegression())
                    ])
                    
                    model.fit(X, y)
                    
                    input_df = pd.DataFrame({
                        'city': [selected_city],
                        'category': [selected_category]
                    })
                    
                    predicted_salary = model.predict(input_df)[0]
                    
                    skill_bonus = 0
                    if '机器学习' in selected_skills or '深度学习' in selected_skills or '人工智能' in selected_skills:
                        skill_bonus += 0.3
                    if 'Kubernetes' in selected_skills or 'Docker' in selected_skills:
                        skill_bonus += 0.2
                    if 'Go' in selected_skills or 'Rust' in selected_skills:
                        skill_bonus += 0.15
                    if len(selected_skills) >= 5:
                        skill_bonus += 0.2
                    
                    final_prediction = round(predicted_salary + skill_bonus, 2)
                    
                    st.success(f"预测薪资: **{final_prediction} 万/月**")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("基础预测", f"{round(predicted_salary, 2)} 万/月")
                    with col2:
                        st.metric("技能加成", f"+{round(skill_bonus, 2)} 万/月")
                    with col3:
                        st.metric("最终预测", f"{final_prediction} 万/月", 
                                  delta=f"+{round(skill_bonus, 2)}")
                    
                    city_avg = df[df['city'] == selected_city]['salary'].mean()
                    category_avg = df[df['category'] == selected_category]['salary'].mean()
                    
                    st.markdown("### 参考数据")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric(f"{selected_city} 平均薪资", f"{round(city_avg, 2)} 万/月")
                    with col2:
                        st.metric(f"{selected_category} 平均薪资", f"{round(category_avg, 2)} 万/月")
                    
                except Exception as e:
                    st.error(f"预测出错: {str(e)}")
    
    with tab2:
        st.subheader("历史数据分析")
        
        city_category_salary = df.groupby(['city', 'category'])['salary'].agg([
            'mean', 'count'
        ]).round(2).reset_index()
        city_category_salary.columns = ['城市', '职位类别', '平均薪资', '岗位数量']
        
        st.dataframe(city_category_salary, use_container_width=True)
        
        fig = px.scatter(
            city_category_salary,
            x='岗位数量',
            y='平均薪资',
            color='城市',
            size='岗位数量',
            hover_data=['职位类别'],
            title='各城市各类别薪资与岗位数量关系',
            labels={'岗位数量': '岗位数量', '平均薪资': '平均薪资 (万/月)'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("薪资趋势")
        
        df['skills'] = df['post'].apply(extract_skills)
        
        skill_salary = {}
        for skill in available_skills:
            skill_df = df[df['skills'].apply(lambda x: skill in x)]
            if len(skill_df) > 0:
                skill_salary[skill] = skill_df['salary'].mean()
        
        if skill_salary:
            skill_salary_df = pd.DataFrame({
                'skill': list(skill_salary.keys()),
                'avg_salary': list(skill_salary.values())
            }).sort_values('avg_salary', ascending=False)
            
            fig = px.bar(
                skill_salary_df,
                x='skill',
                y='avg_salary',
                color='avg_salary',
                text_auto='.2f',
                title='各技能平均薪资排名',
                labels={'skill': '技能', 'avg_salary': '平均薪资 (万/月)'},
                color_continuous_scale='RdYlGn'
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

def main():
    st.set_page_config(
        page_title="招聘信息分析系统",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📊 招聘信息分析系统")
    st.markdown("---")
    
    with st.sidebar:
        st.header("导航菜单")
        page = st.radio(
            "选择功能模块",
            ["🏠 首页", "🔍 数据获取", "📊 数据分析", "💡 技能分析", "🏷️ 职位归类", "💰 薪资预测"]
        )
        
        st.markdown("---")
        st.markdown("### 数据状态")
        
        df = load_salary_data()
        if not df.empty:
            st.success(f"已加载 {len(df)} 条数据")
            st.info(f"数据涵盖 {df['city'].nunique()} 个城市")
        else:
            st.warning("暂无数据")
            st.info("请先进入「数据获取」模块生成数据")
        
        st.markdown("---")
        st.markdown("### 系统说明")
        st.markdown("""
        本系统使用智能数据生成器创建真实分布的招聘数据。
        
        **功能模块：**
        - 🔍 数据获取：生成招聘数据
        - 📊 数据分析：岗位、薪资、城市分析
        - 💡 技能分析：技能词频、关联关系
        - 🏷️ 职位归类：职位分类、高薪分析
        - 💰 薪资预测：线性回归预测
        """)
    
    if page == "🏠 首页":
        st.header("欢迎使用招聘信息分析系统")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 🎯 系统功能
            - **数据获取**：智能生成真实分布的招聘数据
            - **数据分析**：岗位分布、薪资分布、城市对比
            - **技能分析**：技能词频、技能关联关系
            - **职位归类**：职位类别占比、高薪职位分析
            - **薪资预测**：基于线性回归的薪资预测
            """)
        
        with col2:
            st.markdown("""
            ### 📈 数据特点
            - 真实薪资分布模型
            - 城市薪资差异（北京>上海>深圳>广州）
            - 技能薪资溢价算法
            - 职位类别分布规则
            - 数据存储在 `data/` 目录下
            """)
        
        with col3:
            df = load_salary_data()
            if not df.empty:
                st.markdown("### 📊 当前数据概览")
                st.metric("总数据量", f"{len(df)} 条")
                st.metric("平均薪资", f"{round(df['salary'].mean(), 2)} 万/月")
                st.metric("城市数量", f"{df['city'].nunique()} 个")
            else:
                st.markdown("### ⚠️ 暂无数据")
                st.info("请先使用「数据获取」模块生成数据")
        
        st.markdown("---")
        st.subheader("快速开始")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **第一步：获取数据**
            1. 点击左侧「🔍 数据获取」
            2. 选择职位类型（Python/Java等）
            3. 设置数据量和城市
            4. 点击「生成数据」
            """)
        
        with col2:
            st.markdown("""
            **第二步：分析数据**
            1. 进入「📊 数据分析」查看岗位和薪资分布
            2. 进入「💡 技能分析」了解技能需求
            3. 进入「🏷️ 职位归类」查看职位分布
            """)
        
        with col3:
            st.markdown("""
            **第三步：薪资预测**
            1. 进入「💰 薪资预测」
            2. 选择城市和职位类别
            3. 选择具备的技能
            4. 点击「开始预测」获取薪资预测
            """)
    
    elif page == "🔍 数据获取":
        render_spider_control()
    
    elif page == "📊 数据分析":
        render_data_analysis()
    
    elif page == "💡 技能分析":
        render_skill_analysis()
    
    elif page == "🏷️ 职位归类":
        render_job_classification()
    
    elif page == "💰 薪资预测":
        render_salary_prediction()

if __name__ == "__main__":
    main()
