"""
DeepFace y FaceNet - Principios de Redes Siamesas
Aplicación completa con visualización mejorada
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageDraw, ImageTk
import numpy as np
import random
import os
import time

# ============================================================================
# SIMULADORES DE REDES NEURONALES
# ============================================================================

class DeepFaceSimulator:
    """Simulador de DeepFace (2014)"""
    
    def __init__(self):
        self.pesos_compartidos = True
        self.embedding_size = 128
        self.num_capas_cnn = 9
        self.fc_size = 4096
        self.cache = {}
        
    def extraer_embedding(self, imagen, seed=None):
        """Extrae embedding de una imagen"""
        if seed is not None and seed in self.cache:
            return self.cache[seed]
        
        # Simular extracción de embedding
        np.random.seed(seed if seed else 42)
        
        # Características basadas en la imagen
        if imagen is not None:
            intensidad = np.mean(imagen) if imagen.ndim == 2 else np.mean(imagen, axis=(0,1))
            embedding = np.random.randn(self.embedding_size) * 0.1
            embedding[0] = intensidad * 2
            embedding[1] = np.std(imagen) if imagen.ndim == 2 else np.std(imagen, axis=(0,1))
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        else:
            embedding = np.random.randn(self.embedding_size)
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        if seed is not None:
            self.cache[seed] = embedding
        
        return embedding
    
    def comparar_embeddings(self, emb1, emb2):
        """Compara dos embeddings usando distancia coseno"""
        if emb1 is None or emb2 is None:
            return 1.0
        
        # Distancia coseno
        dot = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 1.0
        
        cos_sim = dot / (norm1 * norm2)
        return np.clip(1 - cos_sim, 0, 2)


class FaceNetSimulator:
    """Simulador de FaceNet (2015)"""
    
    def __init__(self):
        self.pesos_compartidos = True
        self.embedding_size = 128
        self.margin = 0.2
        self.cache = {}
        
    def extraer_embedding(self, imagen, seed=None):
        """Extrae embedding de una imagen"""
        if seed is not None and seed in self.cache:
            return self.cache[seed]
        
        np.random.seed(seed if seed else 42)
        
        if imagen is not None:
            intensidad = np.mean(imagen) if imagen.ndim == 2 else np.mean(imagen, axis=(0,1))
            embedding = np.random.randn(self.embedding_size)
            embedding[0] = intensidad * 3
            embedding[1] = np.std(imagen) if imagen.ndim == 2 else np.std(imagen, axis=(0,1))
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        else:
            embedding = np.random.randn(self.embedding_size)
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        if seed is not None:
            self.cache[seed] = embedding
        
        return embedding
    
    def calcular_triplet_loss(self, anchor, positive, negative):
        """Calcula triplet loss y distancias"""
        d_ap = np.linalg.norm(anchor - positive)
        d_an = np.linalg.norm(anchor - negative)
        loss = max(d_ap - d_an + self.margin, 0)
        return loss, d_ap, d_an


class GeneradorImagenes:
    """Generador de imágenes sintéticas"""
    
    @staticmethod
    def generar_rostro(seed=None, variacion=0.0):
        """Genera una imagen de rostro sintética"""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        size = 64
        imagen = np.zeros((size, size), dtype=np.float32)
        
        # Cabeza
        cx, cy = size//2, size//2
        rx, ry = size//3, size//4 + int(variacion * 5)
        
        for i in range(size):
            for j in range(size):
                dx = (i - cx) / rx
                dy = (j - cy) / ry
                if dx*dx + dy*dy <= 1:
                    intensidad = 0.5 + 0.5 * (1 - (dx*dx + dy*dy))
                    intensidad += np.random.randn() * 0.05
                    imagen[i, j] = np.clip(intensidad, 0, 1)
        
        # Ojos
        for ox, oy in [(-10, -5), (10, -5)]:
            for i in range(-3, 4):
                for j in range(-3, 4):
                    if i*i + j*j <= 4:
                        x, y = cx + ox + i, cy + oy + j
                        if 0 <= x < size and 0 <= y < size:
                            imagen[x, y] = 0.1
        
        # Boca
        for i in range(-8, 9):
            x = cx + i
            y = cy + 10 + int(3 * (1 - (i/8)**2))
            if 0 <= x < size and 0 <= y < size:
                imagen[x, y] = 0.3
        
        # Variación
        if variacion > 0:
            ruido = np.random.randn(size, size) * variacion * 0.15
            imagen = np.clip(imagen + ruido, 0, 1)
        
        return imagen
    
    @staticmethod
    def array_a_imagen(arr):
        """Convierte array numpy a imagen PIL"""
        if arr is None:
            arr = np.zeros((64, 64), dtype=np.float32)
        
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = (arr * 255).astype(np.uint8)
        return Image.fromarray(arr)
    
    @staticmethod
    def procesar_imagen_cargada(ruta):
        """Procesa una imagen cargada del disco"""
        try:
            img = Image.open(ruta)
            if img.mode != 'L':
                img = img.convert('L')
            img = img.resize((64, 64), Image.Resampling.LANCZOS)
            arr = np.array(img, dtype=np.float32) / 255.0
            return arr
        except Exception as e:
            print(f"Error: {e}")
            return None


# ============================================================================
# APLICACIÓN PRINCIPAL
# ============================================================================

class AplicacionRedesSiamesas:
    """Aplicación principal"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("DeepFace y FaceNet - Principios de Redes Siamesas")
        self.root.geometry("1400x950")
        self.root.configure(bg='#f0f0f0')
        
        # Inicializar
        self.deepface = DeepFaceSimulator()
        self.facenet = FaceNetSimulator()
        self.generador = GeneradorImagenes()
        
        # Almacenar datos
        self.embeddings = {}
        self.imagenes = {}
        self.seeds = {}
        self.rutas = {}
        self.historial = []
        
        # Variables para control de pestañas
        self.df_img1 = None
        self.df_img2 = None
        self.fn_anchor = None
        self.fn_positive = None
        self.fn_negative = None
        
        # Crear interfaz
        self._crear_menu()
        self._crear_status_bar()
        self._crear_notebook()
        self._crear_pestanas()
        
        # Cargar ejemplos
        self.root.after(100, self.cargar_ejemplos_iniciales)
    
    # ========================================================================
    # MÉTODOS DE INTERFAZ
    # ========================================================================
    
    def _crear_menu(self):
        """Crea el menú principal"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # Archivo
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Archivo", menu=file_menu)
        file_menu.add_command(label="Cargar Imagen 1", 
                            command=lambda: self.cargar_imagen('df1'))
        file_menu.add_command(label="Cargar Imagen 2", 
                            command=lambda: self.cargar_imagen('df2'))
        file_menu.add_separator()
        file_menu.add_command(label="Cargar Anchor", 
                            command=lambda: self.cargar_imagen('anchor'))
        file_menu.add_command(label="Cargar Positive", 
                            command=lambda: self.cargar_imagen('positive'))
        file_menu.add_command(label="Cargar Negative", 
                            command=lambda: self.cargar_imagen('negative'))
        file_menu.add_separator()
        file_menu.add_command(label="Reiniciar", command=self.reiniciar)
        file_menu.add_separator()
        file_menu.add_command(label="Salir", command=self.root.quit)
        
        # Ejemplos
        ejemplos_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Ejemplos", menu=ejemplos_menu)
        ejemplos_menu.add_command(label="DeepFace - Misma Persona", 
                                command=lambda: self.cargar_deepface_ejemplo(1))
        ejemplos_menu.add_command(label="DeepFace - Personas Diferentes", 
                                command=lambda: self.cargar_deepface_ejemplo(2))
        ejemplos_menu.add_separator()
        ejemplos_menu.add_command(label="FaceNet - Tripleta", 
                                command=self.generar_tripleta)
        ejemplos_menu.add_command(label="FaceNet - Aleatoria", 
                                command=self.generar_tripleta_aleatoria)
        
        # Ayuda
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Ayuda", menu=help_menu)
        help_menu.add_command(label="Documentación", command=self.mostrar_documentacion)
        help_menu.add_command(label="Acerca de", command=self.mostrar_acerca_de)
    
    def _crear_status_bar(self):
        """Crea la barra de estado"""
        self.status_frame = tk.Frame(self.root, bd=1, relief=tk.SUNKEN)
        self.status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.status_label = tk.Label(self.status_frame, text="✅ Listo", anchor=tk.W)
        self.status_label.pack(side=tk.LEFT, padx=5)
        
        self.op_count_label = tk.Label(self.status_frame, text="Operaciones: 0", anchor=tk.E)
        self.op_count_label.pack(side=tk.RIGHT, padx=10)
    
    def _crear_notebook(self):
        """Crea el notebook"""
        style = ttk.Style()
        style.configure('TNotebook.Tab', font=('Arial', 11, 'bold'))
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
    
    def _crear_pestanas(self):
        """Crea todas las pestañas"""
        self._crear_pestana_deepface()
        self._crear_pestana_facenet()
        self._crear_pestana_comparacion()
        self._crear_pestana_educativa()
    
    # ========================================================================
    # PESTAÑA DEEPFACE
    # ========================================================================
    
    def _crear_pestana_deepface(self):
        """Crea la pestaña de DeepFace"""
        tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(tab, text="🔍 DeepFace")
        
        # Header
        header = tk.Frame(tab, bg='#2c3e50', height=70)
        header.pack(fill='x')
        header.pack_propagate(False)
        
        tk.Label(header, text="DeepFace (2014)", font=('Arial', 20, 'bold'),
                bg='#2c3e50', fg='white').pack(side='left', padx=20, pady=10)
        tk.Label(header, text="Alineación 3D → 9 CNN → FC 4096 → Embedding 128",
                bg='#2c3e50', fg='#ecf0f1', font=('Arial', 12)).pack(side='left', padx=20)
        
        # Contenedor principal
        main = tk.Frame(tab, bg='white')
        main.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Panel izquierdo - Imágenes
        left = tk.LabelFrame(main, text="Imágenes y Embeddings",
                            font=('Arial', 12, 'bold'), padx=10, pady=10, bg='white')
        left.pack(side='left', fill='both', expand=True)
        
        # Frame de imágenes
        img_frame = tk.Frame(left, bg='white')
        img_frame.pack(pady=10)
        
        # Imagen 1
        f1 = tk.Frame(img_frame, bg='white')
        f1.pack(side='left', padx=10)
        self.df_canvas1 = tk.Canvas(f1, width=220, height=220, bg='#e8e8e8', relief='ridge', bd=2)
        self.df_canvas1.pack()
        tk.Label(f1, text="Imagen 1", font=('Arial', 10, 'bold'), bg='white').pack()
        self.df_label1 = tk.Label(f1, text="", font=('Arial', 8), bg='white')
        self.df_label1.pack()
        
        # Imagen 2
        f2 = tk.Frame(img_frame, bg='white')
        f2.pack(side='left', padx=10)
        self.df_canvas2 = tk.Canvas(f2, width=220, height=220, bg='#e8e8e8', relief='ridge', bd=2)
        self.df_canvas2.pack()
        tk.Label(f2, text="Imagen 2", font=('Arial', 10, 'bold'), bg='white').pack()
        self.df_label2 = tk.Label(f2, text="", font=('Arial', 8), bg='white')
        self.df_label2.pack()
        
        # Embeddings
        embed_frame = tk.LabelFrame(left, text="Embeddings (128 dimensiones)",
                                   padx=10, pady=5, bg='white', font=('Arial', 10, 'bold'))
        embed_frame.pack(fill='x', pady=10)
        
        self.df_embed1 = tk.Label(embed_frame, text="Embedding 1: [128 dims]",
                                 font=('Courier', 9), bg='white')
        self.df_embed1.pack(anchor='w', pady=2)
        self.df_embed2 = tk.Label(embed_frame, text="Embedding 2: [128 dims]",
                                 font=('Courier', 9), bg='white')
        self.df_embed2.pack(anchor='w', pady=2)
        
        # Resultado
        res_frame = tk.Frame(left, bg='white')
        res_frame.pack(pady=10)
        
        tk.Label(res_frame, text="Distancia:", font=('Arial', 12), bg='white').pack(side='left')
        self.df_dist = tk.Label(res_frame, text="0.0000", font=('Arial', 16, 'bold'),
                               fg='#2c3e50', bg='white')
        self.df_dist.pack(side='left', padx=10)
        self.df_resultado = tk.Label(res_frame, text="", font=('Arial', 12, 'bold'), bg='white')
        self.df_resultado.pack(side='left', padx=10)
        
        # Botones
        btn_frame = tk.Frame(left, bg='white')
        btn_frame.pack(pady=10)
        
        tk.Button(btn_frame, text="📁 Cargar 1", 
                 command=lambda: self.cargar_imagen('df1'),
                 bg='#3498db', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📁 Cargar 2", 
                 command=lambda: self.cargar_imagen('df2'),
                 bg='#3498db', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📊 Comparar", command=self.comparar_deepface,
                 bg='#2ecc71', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="🔄 Ejemplo 1", 
                 command=lambda: self.cargar_deepface_ejemplo(1),
                 bg='#f39c12', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="🔄 Ejemplo 2", 
                 command=lambda: self.cargar_deepface_ejemplo(2),
                 bg='#f39c12', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="🎲 Aleatorio", command=self.generar_deepface_aleatorio,
                 bg='#9b59b6', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        
        # Panel derecho - Arquitectura
        right = tk.LabelFrame(main, text="Arquitectura DeepFace",
                             font=('Arial', 12, 'bold'), padx=10, pady=10, bg='white')
        right.pack(side='right', fill='both', expand=True)
        
        self.df_arq_canvas = tk.Canvas(right, bg='white')
        self.df_arq_canvas.pack(fill='both', expand=True)
        self.df_arq_canvas.bind('<Configure>', self._dibujar_arq_deepface)
    
    # ========================================================================
    # PESTAÑA FACENET
    # ========================================================================
    
    def _crear_pestana_facenet(self):
        """Crea la pestaña de FaceNet"""
        tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(tab, text="🎯 FaceNet")
        
        # Header
        header = tk.Frame(tab, bg='#2c3e50', height=70)
        header.pack(fill='x')
        header.pack_propagate(False)
        
        tk.Label(header, text="FaceNet (2015)", font=('Arial', 20, 'bold'),
                bg='#2c3e50', fg='white').pack(side='left', padx=20, pady=10)
        tk.Label(header, text="Inception/ResNet → Embedding 128 → Triplet Loss",
                bg='#2c3e50', fg='#ecf0f1', font=('Arial', 12)).pack(side='left', padx=20)
        
        # Contenedor principal
        main = tk.Frame(tab, bg='white')
        main.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Panel tripleta
        triplet = tk.LabelFrame(main, text="Tripleta (Anchor, Positive, Negative)",
                               font=('Arial', 12, 'bold'), padx=10, pady=10, bg='white')
        triplet.pack(fill='x', pady=5)
        
        img_frame = tk.Frame(triplet, bg='white')
        img_frame.pack(pady=10)
        
        # Anchor
        fa = tk.Frame(img_frame, bg='white')
        fa.pack(side='left', padx=10)
        self.fn_canvas_a = tk.Canvas(fa, width=160, height=160, bg='#e8e8e8', relief='ridge', bd=2)
        self.fn_canvas_a.pack()
        tk.Label(fa, text="Anchor (A)", font=('Arial', 10, 'bold'), bg='white').pack()
        self.fn_label_a = tk.Label(fa, text="", font=('Arial', 8), bg='white')
        self.fn_label_a.pack()
        
        # Positive
        fp = tk.Frame(img_frame, bg='white')
        fp.pack(side='left', padx=10)
        self.fn_canvas_p = tk.Canvas(fp, width=160, height=160, bg='#e8e8e8', relief='ridge', bd=2)
        self.fn_canvas_p.pack()
        tk.Label(fp, text="Positive (P)", font=('Arial', 10, 'bold'), bg='white').pack()
        self.fn_label_p = tk.Label(fp, text="", font=('Arial', 8), bg='white')
        self.fn_label_p.pack()
        
        # Negative
        fn = tk.Frame(img_frame, bg='white')
        fn.pack(side='left', padx=10)
        self.fn_canvas_n = tk.Canvas(fn, width=160, height=160, bg='#e8e8e8', relief='ridge', bd=2)
        self.fn_canvas_n.pack()
        tk.Label(fn, text="Negative (N)", font=('Arial', 10, 'bold'), bg='white').pack()
        self.fn_label_n = tk.Label(fn, text="", font=('Arial', 8), bg='white')
        self.fn_label_n.pack()
        
        # Distancias
        dist_frame = tk.Frame(triplet, bg='white')
        dist_frame.pack(pady=10)
        
        self.fn_dap = tk.Label(dist_frame, text="d(A,P) = 0.0000", font=('Arial', 12), bg='white')
        self.fn_dap.pack(side='left', padx=20)
        self.fn_dan = tk.Label(dist_frame, text="d(A,N) = 0.0000", font=('Arial', 12), bg='white')
        self.fn_dan.pack(side='left', padx=20)
        self.fn_loss = tk.Label(dist_frame, text="Triplet Loss = 0.0000", 
                               font=('Arial', 12, 'bold'), bg='white')
        self.fn_loss.pack(side='left', padx=20)
        self.fn_cond = tk.Label(dist_frame, text="", font=('Arial', 12, 'bold'), bg='white')
        self.fn_cond.pack(side='left', padx=20)
        
        # Botones
        btn_frame = tk.Frame(triplet, bg='white')
        btn_frame.pack(pady=10)
        
        tk.Button(btn_frame, text="📁 Cargar Anchor", 
                 command=lambda: self.cargar_imagen('anchor'),
                 bg='#3498db', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📁 Cargar Positive", 
                 command=lambda: self.cargar_imagen('positive'),
                 bg='#2ecc71', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📁 Cargar Negative", 
                 command=lambda: self.cargar_imagen('negative'),
                 bg='#e74c3c', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="📊 Calcular", command=self.calcular_facenet,
                 bg='#f39c12', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="🔄 Tripleta", command=self.generar_tripleta,
                 bg='#9b59b6', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(btn_frame, text="🎲 Aleatorio", command=self.generar_tripleta_aleatoria,
                 bg='#e67e22', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        
        # Espacio de embeddings
        embed = tk.LabelFrame(main, text="Espacio de Embeddings (Proyección 2D)",
                             font=('Arial', 12, 'bold'), padx=10, pady=10, bg='white')
        embed.pack(fill='both', expand=True, pady=5)
        
        self.fn_embed_canvas = tk.Canvas(embed, bg='white')
        self.fn_embed_canvas.pack(fill='both', expand=True)
    
    # ========================================================================
    # PESTAÑA COMPARACIÓN
    # ========================================================================
    
    def _crear_pestana_comparacion(self):
        """Crea la pestaña de Comparación"""
        tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(tab, text="📊 Comparación")
        
        main = tk.Frame(tab, bg='white')
        main.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Tabla
        table_frame = tk.LabelFrame(main, text="DeepFace vs FaceNet",
                                   font=('Arial', 14, 'bold'), padx=10, pady=10, bg='white')
        table_frame.pack(fill='both', expand=True)
        
        columns = ('Característica', 'DeepFace', 'FaceNet')
        tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=14)
        
        tree.heading('Característica', text='Característica')
        tree.heading('DeepFace', text='DeepFace (2014)')
        tree.heading('FaceNet', text='FaceNet (2015)')
        
        tree.column('Característica', width=200)
        tree.column('DeepFace', width=320)
        tree.column('FaceNet', width=320)
        
        datos = [
            ('Año', '2014', '2015'),
            ('Institución', 'Facebook AI Research', 'Google'),
            ('Arquitectura', 'Alineación 3D → 9 CNN → FC 4096', 'Inception/ResNet'),
            ('Embedding', '128 dimensiones', '128 dimensiones'),
            ('Loss Function', 'Softmax Cross-Entropy', 'Triplet Loss'),
            ('Preprocesamiento', 'Alineación 3D (67 puntos)', 'Normalización L2'),
            ('Pesos Compartidos', '✅ Sí (Red Siamesa)', '✅ Sí (Red Siamesa)'),
            ('One-shot Learning', '❌ No', '✅ Sí'),
            ('Principio Siamés', '✅ Sí', '✅ Sí'),
            ('Entrenamiento', 'Clasificación', 'Triplet Mining'),
            ('Aplicaciones', 'Verificación facial', 'Reconocimiento facial'),
            ('Precisión (LFW)', '97.35%', '99.63%'),
        ]
        
        for dato in datos:
            tree.insert('', 'end', values=dato)
        
        tree.pack(fill='both', expand=True)
        
        # Botones
        demo_frame = tk.Frame(main, bg='white')
        demo_frame.pack(fill='x', pady=10)
        
        tk.Button(demo_frame, text="✅ Demostrar Principio Siamés", 
                 command=self.demostrar_principio_siames,
                 bg='#2ecc71', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(demo_frame, text="📊 Conclusión", command=self.mostrar_conclusion,
                 bg='#3498db', fg='white', padx=10, pady=5).pack(side='left', padx=5)
        
        # Conclusión
        self.conclusion_label = tk.Label(main, text="", font=('Arial', 12),
                                        wraplength=1100, justify='center',
                                        bg='#f0f8ff', relief='ridge', bd=2,
                                        padx=20, pady=20)
        self.conclusion_label.pack(fill='x', pady=10)
        self.mostrar_conclusion()
    
    # ========================================================================
    # PESTAÑA EDUCATIVA
    # ========================================================================
    
    def _crear_pestana_educativa(self):
        """Crea la pestaña educativa"""
        tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(tab, text="📚 Educativo")
        
        main = tk.Frame(tab, bg='white')
        main.pack(fill='both', expand=True, padx=20, pady=20)
        
        tk.Label(main, text="Redes Siamesas en DeepFace y FaceNet",
                font=('Arial', 22, 'bold'), bg='white').pack(pady=10)
        
        text_frame = tk.Frame(main, bg='white')
        text_frame.pack(fill='both', expand=True)
        
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side='right', fill='y')
        
        text_widget = tk.Text(text_frame, wrap='word', yscrollcommand=scrollbar.set,
                             font=('Arial', 11), bg='#f8f9fa', padx=20, pady=20)
        text_widget.pack(fill='both', expand=True)
        scrollbar.config(command=text_widget.yview)
        
        contenido = """
        ======================================================================
        REDES SIAMESAS EN DEEPFACE Y FACENET
        ======================================================================
        
        1. ¿QUÉ ES UNA RED SIAMESA?
        
        Una red siamesa es una arquitectura de red neuronal que utiliza dos o 
        más redes idénticas con los mismos parámetros (pesos compartidos).
        
        CARACTERÍSTICAS PRINCIPALES:
        • Pesos compartidos entre todas las ramas
        • Extracción de características en el mismo espacio
        • Comparación mediante funciones de distancia
        • Aprendizaje de similitudes entre pares de datos
        
        ======================================================================
        
        2. DEEPFACE (2014)
        
        DeepFace fue desarrollado por Facebook AI Research y fue uno de los 
        primeros sistemas en lograr precisión humana en reconocimiento facial.
        
        ARQUITECTURA:
        1. Alineación 3D del rostro (67 puntos faciales)
        2. 9 capas CNN con conexiones locales
        3. Capa fully connected de 4096 neuronas
        4. Embedding de 128 dimensiones
        
        USO DE PRINCIPIOS SIAMESES:
        • La misma red procesa ambas imágenes
        • Pesos compartidos en todas las capas
        • Los embeddings se generan en el mismo espacio
        • Comparación mediante distancia coseno
        
        ======================================================================
        
        3. FACENET (2015)
        
        FaceNet fue desarrollado por Google y introduce el concepto de 
        triplet loss para aprendizaje de embeddings faciales.
        
        ARQUITECTURA:
        1. Backbone: Inception (Inception-v3) o ResNet
        2. Capa de embedding de 128 dimensiones
        3. Normalización L2 del embedding
        4. Triplet Loss como función de pérdida
        
        USO DE PRINCIPIOS SIAMESES:
        • La misma red procesa Anchor, Positive y Negative
        • Pesos compartidos en toda la tripleta
        • Embeddings en el mismo espacio
        • Comparación mediante distancias Euclidianas
        
        ======================================================================
        
        4. TRIPLET LOSS EXPLICADO
        
        El triplet loss es una función de pérdida que:
        • Minimiza la distancia entre Anchor y Positive
        • Maximiza la distancia entre Anchor y Negative
        • Asegura que d(A,P) + margin < d(A,N)
        
        FÓRMULA: L = max(d(A,P) - d(A,N) + margin, 0)
        
        ======================================================================
        
        5. COMPARACIÓN DIRECTA
        
        DeepFace (2014)          vs          FaceNet (2015)
        -----------------------------------------------
        Clasificación Softmax                Triplet Loss
        Sin one-shot learning                One-shot learning
        3D alignment                         L2 Normalization
        9 CNN layers                         Inception/ResNet
        
        AMBAS USAN PESOS COMPARTIDOS → PRINCIPIO SIAMÉS
        
        ======================================================================
        
        6. CONCLUSIÓN
        
        Tanto DeepFace como FaceNet utilizan principios de redes siamesas:
        
        ✅ Pesos compartidos entre ramas
        ✅ Extracción de embeddings en el mismo espacio
        ✅ Comparación mediante distancias
        ✅ Aprendizaje de similitudes
        
        FaceNet extiende el concepto con triplet loss para permitir 
        one-shot learning y mejor generalización.
        
        ======================================================================
        """
        
        text_widget.insert('1.0', contenido)
        text_widget.config(state='disabled')
    
    # ========================================================================
    # MÉTODOS DE DIBUJO
    # ========================================================================
    
    def _dibujar_arq_deepface(self, event=None):
        """Dibuja la arquitectura de DeepFace"""
        canvas = self.df_arq_canvas
        canvas.delete('all')
        
        w = canvas.winfo_width() if canvas.winfo_width() > 100 else 900
        h = canvas.winfo_height() if canvas.winfo_height() > 100 else 400
        
        capas = [
            ('Entrada', '#2ecc71'),
            ('Alineación\n3D', '#3498db'),
            ('CNN\nx9', '#f39c12'),
            ('FC\n4096', '#9b59b6'),
            ('Embedding\n128', '#e74c3c'),
        ]
        
        x_start = 50
        y_center = h // 2
        spacing = (w - 100) // (len(capas) + 1)
        
        for i, (nombre, color) in enumerate(capas):
            x = x_start + i * spacing
            
            canvas.create_rectangle(x-40, y_center-40, x+40, y_center+40,
                                  fill=color, outline='black', width=2)
            canvas.create_text(x, y_center, text=nombre, font=('Arial', 9, 'bold'),
                             fill='white', justify='center')
            
            if i < len(capas) - 1:
                x2 = x_start + (i + 1) * spacing
                canvas.create_line(x+40, y_center, x2-40, y_center,
                                 arrow=tk.LAST, width=2)
        
        y_flow = y_center + 80
        canvas.create_line(50, y_flow, w-50, y_flow, dash=(5,5), width=1)
        canvas.create_text(w//2, y_flow+20,
                          text="Dos imágenes → Misma red → Dos embeddings → Comparación",
                          font=('Arial', 10))
        
        canvas.create_text(w//2, 30, text="✅ Pesos Compartidos (Red Siamesa)",
                          font=('Arial', 14, 'bold'), fill='#2ecc71')
    
    def _dibujar_espacio_embeddings(self, canvas, puntos, labels, colores):
        """Dibuja el espacio de embeddings"""
        canvas.delete('all')
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        
        if w < 10 or h < 10:
            return
        
        margin = 50
        canvas.create_line(margin, h-margin, w-margin, h-margin, arrow=tk.LAST)
        canvas.create_line(margin, h-margin, margin, margin, arrow=tk.LAST)
        canvas.create_text(w-margin-10, h-margin+10, text="Componente 1", font=('Arial', 9))
        canvas.create_text(margin-10, margin+10, text="Componente 2", font=('Arial', 9))
        
        if puntos:
            xs = [p[0] for p in puntos]
            ys = [p[1] for p in puntos]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            range_x = max_x - min_x if max_x > min_x else 1
            range_y = max_y - min_y if max_y > min_y else 1
            
            for i, (x, y) in enumerate(puntos):
                cx = margin + (x - min_x) / range_x * (w - 2*margin)
                cy = margin + (y - min_y) / range_y * (h - 2*margin)
                cy = h - cy + margin
                
                radio = 15 if i == 0 else 12
                color = colores[i % len(colores)]
                canvas.create_oval(cx-radio, cy-radio, cx+radio, cy+radio,
                                 fill=color, outline='black', width=2)
                canvas.create_text(cx, cy-25, text=labels[i], font=('Arial', 9, 'bold'))
    
    # ========================================================================
    # MÉTODOS DE CARGA DE IMÁGENES
    # ========================================================================
    
    def cargar_imagen(self, destino):
        """Carga una imagen externa"""
        tipos = [("Imágenes", "*.jpg *.jpeg *.png *.bmp *.gif")]
        ruta = filedialog.askopenfilename(title="Seleccionar imagen", filetypes=tipos)
        
        if not ruta:
            return
        
        arr = self.generador.procesar_imagen_cargada(ruta)
        if arr is None:
            messagebox.showerror("Error", "No se pudo cargar la imagen")
            return
        
        nombre = os.path.basename(ruta)[:20]
        seed = hash(ruta + destino) % 10000
        
        if destino == 'df1':
            self.imagenes['df1'] = arr
            self.seeds['df1'] = seed
            self.rutas['df1'] = ruta
            self._mostrar_imagen(self.df_canvas1, arr, 220, 220)
            self.df_label1.config(text=nombre)
            self.embeddings['df1'] = self.deepface.extraer_embedding(arr, seed)
            self.df_embed1.config(text=f"Embedding 1: {self.embeddings['df1'][:5].round(3)}...")
            self._actualizar_status(f"Imagen 1 cargada: {nombre}")
            
        elif destino == 'df2':
            self.imagenes['df2'] = arr
            self.seeds['df2'] = seed
            self.rutas['df2'] = ruta
            self._mostrar_imagen(self.df_canvas2, arr, 220, 220)
            self.df_label2.config(text=nombre)
            self.embeddings['df2'] = self.deepface.extraer_embedding(arr, seed)
            self.df_embed2.config(text=f"Embedding 2: {self.embeddings['df2'][:5].round(3)}...")
            self._actualizar_status(f"Imagen 2 cargada: {nombre}")
            
        elif destino == 'anchor':
            self.imagenes['fn_anchor'] = arr
            self.seeds['fn_anchor'] = seed
            self.rutas['fn_anchor'] = ruta
            self._mostrar_imagen(self.fn_canvas_a, arr, 160, 160)
            self.fn_label_a.config(text=nombre)
            self.embeddings['fn_anchor'] = self.facenet.extraer_embedding(arr, seed)
            self._actualizar_status(f"Anchor cargado: {nombre}")
            
        elif destino == 'positive':
            self.imagenes['fn_positive'] = arr
            self.seeds['fn_positive'] = seed
            self.rutas['fn_positive'] = ruta
            self._mostrar_imagen(self.fn_canvas_p, arr, 160, 160)
            self.fn_label_p.config(text=nombre)
            self.embeddings['fn_positive'] = self.facenet.extraer_embedding(arr, seed)
            self._actualizar_status(f"Positive cargado: {nombre}")
            
        elif destino == 'negative':
            self.imagenes['fn_negative'] = arr
            self.seeds['fn_negative'] = seed
            self.rutas['fn_negative'] = ruta
            self._mostrar_imagen(self.fn_canvas_n, arr, 160, 160)
            self.fn_label_n.config(text=nombre)
            self.embeddings['fn_negative'] = self.facenet.extraer_embedding(arr, seed)
            self._actualizar_status(f"Negative cargado: {nombre}")
    
    def _mostrar_imagen(self, canvas, arr, width, height):
        """Muestra una imagen en un canvas"""
        if arr is None:
            canvas.delete('all')
            canvas.create_text(width//2, height//2, text="Sin imagen",
                              fill='gray', font=('Arial', 10))
            return
        
        img = self.generador.array_a_imagen(arr)
        img = img.resize((width, height), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        
        canvas.delete('all')
        canvas.create_image(width//2, height//2, image=photo)
        canvas.image = photo
    
    # ========================================================================
    # MÉTODOS DEEPFACE
    # ========================================================================
    
    def cargar_deepface_ejemplo(self, ejemplo):
        """Carga un ejemplo para DeepFace"""
        if ejemplo == 1:
            seed1, seed2 = 42, 43
            var1, var2 = 0.0, 0.1
            label1, label2 = "Persona A (1)", "Persona A (2)"
        else:
            seed1, seed2 = 100, 200
            var1, var2 = 0.0, 0.3
            label1, label2 = "Persona X", "Persona Y"
        
        img1 = self.generador.generar_rostro(seed1, var1)
        img2 = self.generador.generar_rostro(seed2, var2)
        
        self.imagenes['df1'] = img1
        self.imagenes['df2'] = img2
        self.seeds['df1'] = seed1
        self.seeds['df2'] = seed2
        
        self._mostrar_imagen(self.df_canvas1, img1, 220, 220)
        self._mostrar_imagen(self.df_canvas2, img2, 220, 220)
        self.df_label1.config(text=label1)
        self.df_label2.config(text=label2)
        
        emb1 = self.deepface.extraer_embedding(img1, seed1)
        emb2 = self.deepface.extraer_embedding(img2, seed2)
        
        self.embeddings['df1'] = emb1
        self.embeddings['df2'] = emb2
        
        self.df_embed1.config(text=f"Embedding 1: {emb1[:5].round(3)}...")
        self.df_embed2.config(text=f"Embedding 2: {emb2[:5].round(3)}...")
        
        self.comparar_deepface()
        self._actualizar_status(f"DeepFace: Ejemplo {ejemplo} cargado")
    
    def generar_deepface_aleatorio(self):
        """Genera un par aleatorio"""
        seed1 = random.randint(1, 1000)
        seed2 = random.randint(1, 1000)
        
        img1 = self.generador.generar_rostro(seed1, 0)
        img2 = self.generador.generar_rostro(seed2, random.uniform(0, 0.5))
        
        self.imagenes['df1'] = img1
        self.imagenes['df2'] = img2
        self.seeds['df1'] = seed1
        self.seeds['df2'] = seed2
        
        self._mostrar_imagen(self.df_canvas1, img1, 220, 220)
        self._mostrar_imagen(self.df_canvas2, img2, 220, 220)
        self.df_label1.config(text="Aleatorio 1")
        self.df_label2.config(text="Aleatorio 2")
        
        emb1 = self.deepface.extraer_embedding(img1, seed1)
        emb2 = self.deepface.extraer_embedding(img2, seed2)
        
        self.embeddings['df1'] = emb1
        self.embeddings['df2'] = emb2
        
        self.df_embed1.config(text=f"Embedding 1: {emb1[:5].round(3)}...")
        self.df_embed2.config(text=f"Embedding 2: {emb2[:5].round(3)}...")
        
        self.comparar_deepface()
        self._actualizar_status("DeepFace: Par aleatorio generado")
    
    def comparar_deepface(self):
        """Compara dos imágenes usando DeepFace"""
        if 'df1' not in self.embeddings or 'df2' not in self.embeddings:
            messagebox.showwarning("Error", "Cargue dos ejemplos primero")
            return
        
        dist = self.deepface.comparar_embeddings(self.embeddings['df1'], self.embeddings['df2'])
        
        self.df_dist.config(text=f"{dist:.4f}")
        
        if dist < 0.5:
            self.df_dist.config(fg='#2ecc71')
            self.df_resultado.config(text="✅ Misma persona", fg='#2ecc71')
        else:
            self.df_dist.config(fg='#e74c3c')
            self.df_resultado.config(text="❌ Personas diferentes", fg='#e74c3c')
        
        self._actualizar_status(f"DeepFace: Distancia = {dist:.4f}")
    
    # ========================================================================
    # MÉTODOS FACENET
    # ========================================================================
    
    def generar_tripleta(self):
        """Genera una tripleta para FaceNet"""
        seed_base = random.randint(1, 1000)
        
        anchor = self.generador.generar_rostro(seed_base, 0.0)
        positive = self.generador.generar_rostro(seed_base + 1, 0.05)
        negative = self.generador.generar_rostro(seed_base + 100, 0.3)
        
        self.imagenes['fn_anchor'] = anchor
        self.imagenes['fn_positive'] = positive
        self.imagenes['fn_negative'] = negative
        self.seeds['fn_anchor'] = seed_base
        self.seeds['fn_positive'] = seed_base + 1
        self.seeds['fn_negative'] = seed_base + 100
        
        self._mostrar_imagen(self.fn_canvas_a, anchor, 160, 160)
        self._mostrar_imagen(self.fn_canvas_p, positive, 160, 160)
        self._mostrar_imagen(self.fn_canvas_n, negative, 160, 160)
        self.fn_label_a.config(text="Anchor")
        self.fn_label_p.config(text="Positive")
        self.fn_label_n.config(text="Negative")
        
        emb_a = self.facenet.extraer_embedding(anchor, seed_base)
        emb_p = self.facenet.extraer_embedding(positive, seed_base + 1)
        emb_n = self.facenet.extraer_embedding(negative, seed_base + 100)
        
        self.embeddings['fn_anchor'] = emb_a
        self.embeddings['fn_positive'] = emb_p
        self.embeddings['fn_negative'] = emb_n
        
        self.calcular_facenet()
        self._actualizar_status("FaceNet: Tripleta generada")
    
    def generar_tripleta_aleatoria(self):
        """Genera una tripleta aleatoria"""
        seeds = [random.randint(1, 1000) for _ in range(3)]
        
        anchor = self.generador.generar_rostro(seeds[0], random.uniform(0, 0.1))
        positive = self.generador.generar_rostro(seeds[1], random.uniform(0, 0.2))
        negative = self.generador.generar_rostro(seeds[2], random.uniform(0.2, 0.5))
        
        self.imagenes['fn_anchor'] = anchor
        self.imagenes['fn_positive'] = positive
        self.imagenes['fn_negative'] = negative
        self.seeds['fn_anchor'] = seeds[0]
        self.seeds['fn_positive'] = seeds[1]
        self.seeds['fn_negative'] = seeds[2]
        
        self._mostrar_imagen(self.fn_canvas_a, anchor, 160, 160)
        self._mostrar_imagen(self.fn_canvas_p, positive, 160, 160)
        self._mostrar_imagen(self.fn_canvas_n, negative, 160, 160)
        self.fn_label_a.config(text="Anchor")
        self.fn_label_p.config(text="Positive")
        self.fn_label_n.config(text="Negative")
        
        emb_a = self.facenet.extraer_embedding(anchor, seeds[0])
        emb_p = self.facenet.extraer_embedding(positive, seeds[1])
        emb_n = self.facenet.extraer_embedding(negative, seeds[2])
        
        self.embeddings['fn_anchor'] = emb_a
        self.embeddings['fn_positive'] = emb_p
        self.embeddings['fn_negative'] = emb_n
        
        self.calcular_facenet()
        self._actualizar_status("FaceNet: Tripleta aleatoria generada")
    
    def calcular_facenet(self):
        """Calcula y muestra las distancias de la tripleta"""
        required = ['fn_anchor', 'fn_positive', 'fn_negative']
        if not all(k in self.embeddings for k in required):
            messagebox.showwarning("Error", "Genere una tripleta primero")
            return
        
        emb_a = self.embeddings['fn_anchor']
        emb_p = self.embeddings['fn_positive']
        emb_n = self.embeddings['fn_negative']
        
        loss, d_ap, d_an = self.facenet.calcular_triplet_loss(emb_a, emb_p, emb_n)
        
        self.fn_dap.config(text=f"d(A,P) = {d_ap:.4f}")
        self.fn_dan.config(text=f"d(A,N) = {d_an:.4f}")
        self.fn_loss.config(text=f"Triplet Loss = {loss:.4f}")
        
        if d_ap < d_an:
            self.fn_dap.config(fg='#2ecc71')
            self.fn_dan.config(fg='#e74c3c')
            self.fn_loss.config(fg='#2ecc71')
            self.fn_cond.config(text="✅ Condición satisfecha", fg='#2ecc71')
        else:
            self.fn_dap.config(fg='#e74c3c')
            self.fn_dan.config(fg='#2ecc71')
            self.fn_loss.config(fg='#e74c3c')
            self.fn_cond.config(text="❌ Condición NO satisfecha", fg='#e74c3c')
        
        # Dibujar espacio de embeddings
        puntos = [
            (emb_a[0] * 10, emb_a[1] * 10),
            (emb_p[0] * 10, emb_p[1] * 10),
            (emb_n[0] * 10, emb_n[1] * 10),
        ]
        labels = ['Anchor (A)', 'Positive (P)', 'Negative (N)']
        colores = ['#3498db', '#2ecc71', '#e74c3c']
        self._dibujar_espacio_embeddings(self.fn_embed_canvas, puntos, labels, colores)
        
        self._actualizar_status(f"FaceNet: d(A,P)={d_ap:.4f}, d(A,N)={d_an:.4f}")
    
    # ========================================================================
    # MÉTODOS DE COMPARACIÓN Y DEMOSTRACIÓN
    # ========================================================================
    
    def demostrar_principio_siames(self):
        """Demuestra el principio siamés"""
        mensaje = """
        ✅ DEMOSTRACIÓN: AMBAS USAN PRINCIPIOS DE REDES SIAMESAS
        
        DEEPFACE (2014):
        • Misma red (pesos compartidos) para ambas imágenes
        • Generación de embeddings en el mismo espacio
        • Comparación mediante distancia coseno
        • Flujo: Imagen1 → Red → Embedding1
                  Imagen2 → Red → Embedding2
        
        FACENET (2015):
        • Misma red (pesos compartidos) para toda la tripleta
        • Embeddings en el mismo espacio
        • Comparación mediante distancias Euclidianas
        • Flujo: Anchor → Red → Emb(A)
                  Positive → Red → Emb(P)
                  Negative → Red → Emb(N)
        
        EVIDENCIA:
        ✅ Pesos compartidos entre todas las ramas
        ✅ Extracción en el mismo espacio
        ✅ Comparación mediante distancias
        ✅ Aprendizaje de similitudes
        
        CONCLUSIÓN: AMBAS ARQUITECTURAS UTILIZAN REDES SIAMESAS
        """
        messagebox.showinfo("Principio Siamés", mensaje)
    
    def mostrar_conclusion(self):
        """Muestra la conclusión final"""
        conclusion = """
        ✅ CONCLUSIÓN: DeepFace y FaceNet usan principios de redes siamesas
        
        1. PESOS COMPARTIDOS
           • DeepFace: Misma red para ambas imágenes
           • FaceNet: Misma red para Anchor, Positive y Negative
        
        2. MISMO ESPACIO DE EMBEDDINGS
           • Ambas generan embeddings de 128 dimensiones
           • Los embeddings son comparables en el mismo espacio
        
        3. COMPARACIÓN MEDIANTE DISTANCIAS
           • DeepFace: Distancia coseno
           • FaceNet: Distancia Euclidiana
        
        4. DIFERENCIAS CLAVE
           • DeepFace: Softmax loss, sin one-shot learning
           • FaceNet: Triplet loss, one-shot learning
        
        ✅ AMBAS ARQUITECTURAS SON REDES SIAMESAS
        """
        self.conclusion_label.config(text=conclusion, fg='#2c3e50')
        self._actualizar_status("Conclusión: Ambas usan principios siameses")
    
    # ========================================================================
    # MÉTODOS AUXILIARES
    # ========================================================================
    
    def _actualizar_status(self, mensaje):
        """Actualiza la barra de estado"""
        self.status_label.config(text=f"✅ {mensaje}")
        self.root.update_idletasks()
        
        # Actualizar contador
        self.historial.append(mensaje)
        self.op_count_label.config(text=f"Operaciones: {len(self.historial)}")
    
    def cargar_ejemplos_iniciales(self):
        """Carga ejemplos iniciales"""
        self.cargar_deepface_ejemplo(1)
        self.generar_tripleta()
        self._actualizar_status("Aplicación lista - Ejemplos cargados")
    
    def reiniciar(self):
        """Reinicia la aplicación"""
        if messagebox.askyesno("Reiniciar", "¿Desea reiniciar la aplicación?"):
            self.embeddings.clear()
            self.imagenes.clear()
            self.seeds.clear()
            self.rutas.clear()
            
            # Limpiar canvas
            for canvas in [self.df_canvas1, self.df_canvas2, 
                          self.fn_canvas_a, self.fn_canvas_p, self.fn_canvas_n]:
                canvas.delete('all')
            
            # Resetear etiquetas
            self.df_dist.config(text="0.0000", fg='#2c3e50')
            self.df_resultado.config(text="")
            self.df_embed1.config(text="Embedding 1: [128 dims]")
            self.df_embed2.config(text="Embedding 2: [128 dims]")
            self.df_label1.config(text="")
            self.df_label2.config(text="")
            
            self.fn_dap.config(text="d(A,P) = 0.0000", fg='black')
            self.fn_dan.config(text="d(A,N) = 0.0000", fg='black')
            self.fn_loss.config(text="Triplet Loss = 0.0000", fg='black')
            self.fn_cond.config(text="", fg='black')
            self.fn_label_a.config(text="")
            self.fn_label_p.config(text="")
            self.fn_label_n.config(text="")
            self.fn_embed_canvas.delete('all')
            
            self.cargar_ejemplos_iniciales()
    
    def mostrar_documentacion(self):
        """Muestra la documentación"""
        doc = """
        📚 DOCUMENTACIÓN
        
        OBJETIVO: Demostrar que DeepFace y FaceNet usan redes siamesas
        
        FUNCIONALIDADES:
        1. DeepFace: Carga imágenes, extrae embeddings, compara
        2. FaceNet: Genera tripletas, calcula distancias, visualiza
        3. Comparación: Tabla comparativa y conclusión
        4. Educativo: Teoría de redes siamesas
        
        CÓMO USAR:
        - DeepFace: Cargar 2 imágenes → Comparar
        - FaceNet: Generar tripleta → Calcular
        - Ver resultados visuales en tiempo real
        """
        messagebox.showinfo("Documentación", doc)
    
    def mostrar_acerca_de(self):
        """Muestra información sobre la aplicación"""
        mensaje = """
        DEEPFACE Y FACENET - REDES SIAMESAS
        Versión: 2.0
        Tecnología: Python 3.x + Tkinter + PIL + NumPy
        
        Objetivo: Demostrar que DeepFace y FaceNet usan 
        principios de redes siamesas.
        
        DeepFace (2014) - Facebook AI Research
        FaceNet (2015) - Google
        """
        messagebox.showinfo("Acerca de", mensaje)


# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """Función principal"""
    root = tk.Tk()
    app = AplicacionRedesSiamesas(root)
    
    def on_closing():
        if messagebox.askokcancel("Salir", "¿Desea salir de la aplicación?"):
            root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()