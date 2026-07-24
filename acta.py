"""
FACE RECOGNITION EDUCATIONAL APP - VERSIÓN COMPLETA
A comprehensive Tkinter application demonstrating facial recognition concepts
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import random
import os

# ============================================================================
# CONFIGURATION AND CONSTANTS
# ============================================================================

COLORS = {
    'primary': '#2c3e50',
    'secondary': '#34495e',
    'accent': '#3498db',
    'success': '#27ae60',
    'warning': '#f39c12',
    'danger': '#e74c3c',
    'light': '#ecf0f1',
    'dark': '#2c3e50',
    'text': '#2c3e50',
    'bg': '#f8f9fa'
}

FONT_TITLE = ('Helvetica', 16, 'bold')
FONT_SUBTITLE = ('Helvetica', 12, 'bold')
FONT_NORMAL = ('Helvetica', 10)
FONT_SMALL = ('Helvetica', 9)

# ============================================================================
# SIMULATED FACE RECOGNITION ENGINE
# ============================================================================

class SimulatedFaceEngine:
    """Simulates facial recognition operations without actual deep learning models"""
    
    def __init__(self):
        self.embeddings_db = {}
        self.face_db = {}
        self._initialize_database()
        
    def _initialize_database(self):
        """Create a simulated face database with random embeddings"""
        people = [
            ('Alice', 5),
            ('Bob', 4),
            ('Charlie', 3),
            ('Diana', 4),
            ('Eve', 3),
            ('Frank', 3),
            ('Grace', 3),
            ('Henry', 3),
            ('Ivy', 3),
            ('Jack', 3)
        ]
        
        for person, num_samples in people:
            self.face_db[person] = []
            base_embedding = np.random.randn(128) * 0.5
            for i in range(num_samples):
                variation = np.random.randn(128) * 0.1
                embedding = base_embedding + variation
                embedding = embedding / np.linalg.norm(embedding)
                self.face_db[person].append(embedding)
                img_id = f"{person}_{i+1}"
                self.embeddings_db[img_id] = embedding
                
    def extract_features(self, image_data=None):
        """Simulate feature extraction from an image"""
        if image_data is None:
            embedding = np.random.randn(128) * 0.3
        else:
            seed = hash(str(image_data)) % 10000
            np.random.seed(seed)
            embedding = np.random.randn(128) * 0.3
            np.random.seed(None)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding
    
    def compare_embeddings(self, emb1, emb2, metric='cosine'):
        """Compare two embeddings using specified metric"""
        if metric == 'cosine':
            similarity = np.dot(emb1, emb2)
            return max(0, min(100, (similarity + 1) * 50))
        elif metric == 'euclidean':
            distance = np.linalg.norm(emb1 - emb2)
            similarity = max(0, 100 - distance * 50)
            return min(100, similarity)
        return 50
    
    def verify_faces(self, img1_data, img2_data):
        """Verify if two face images belong to same person"""
        emb1 = self.extract_features(img1_data)
        emb2 = self.extract_features(img2_data)
        similarity = self.compare_embeddings(emb1, emb2)
        is_same = similarity > 70
        
        return {
            'is_same': is_same,
            'confidence': similarity,
            'similarity': similarity,
            'embeddings': (emb1, emb2),
            'explanation': self._generate_verification_explanation(similarity)
        }
    
    def _generate_verification_explanation(self, similarity):
        if similarity > 85:
            return "¡Coincidencia fuerte! Las características faciales son muy similares, indicando alta probabilidad de misma identidad."
        elif similarity > 70:
            return "Coincidencia moderada. Los rostros comparten características similares pero hay algunas diferencias."
        elif similarity > 50:
            return "Coincidencia débil. Algunas características similares pero diferencias significativas detectadas."
        else:
            return "Sin coincidencia. Las características faciales son claramente diferentes."
    
    def one_shot_learning(self, reference_data, query_data, threshold=70):
        """Perform one-shot learning to identify a person from single reference"""
        ref_emb = self.extract_features(reference_data)
        query_emb = self.extract_features(query_data)
        
        results = []
        for person, embeddings in self.face_db.items():
            similarities = [self.compare_embeddings(ref_emb, emb) for emb in embeddings]
            avg_sim = np.mean(similarities)
            results.append({
                'person': person,
                'average_similarity': avg_sim,
                'sample_count': len(embeddings)
            })
        
        results.sort(key=lambda x: x['average_similarity'], reverse=True)
        best_match = results[0] if results else None
        is_match = best_match and best_match['average_similarity'] > threshold
        
        return {
            'best_match': best_match['person'] if best_match else 'Desconocido',
            'is_match': is_match,
            'confidence': best_match['average_similarity'] if best_match else 0,
            'rankings': results,
            'explanation': self._generate_one_shot_explanation(results, threshold)
        }
    
    def _generate_one_shot_explanation(self, rankings, threshold):
        if not rankings:
            return "No se encontraron coincidencias en la base de datos."
        best = rankings[0]
        if best['average_similarity'] > threshold:
            return f"Mejor coincidencia: {best['person']} con {best['average_similarity']:.1f}% de confianza."
        else:
            return f"No se encontró una coincidencia confiable. Mejor candidato: {best['person']} con solo {best['average_similarity']:.1f}% de confianza."
    
    def simulate_siamese_network(self, img1_data, img2_data):
        """Simulate Siamese network processing"""
        emb1 = self.extract_features(img1_data)
        emb2 = self.extract_features(img2_data)
        feature_maps1 = self._generate_feature_maps(emb1)
        feature_maps2 = self._generate_feature_maps(emb2)
        similarity = self.compare_embeddings(emb1, emb2)
        
        return {
            'embeddings': (emb1, emb2),
            'feature_maps': (feature_maps1, feature_maps2),
            'similarity': similarity,
            'is_same': similarity > 70,
            'explanation': self._generate_siamese_explanation(similarity)
        }
    
    def _generate_feature_maps(self, embedding):
        maps = []
        for i in range(3):
            seed = int(np.sum(embedding[i*42:(i+1)*42])) % 100
            np.random.seed(seed)
            feature_map = np.random.randn(8, 8) * 0.5
            np.random.seed(None)
            maps.append(feature_map)
        return np.array(maps)
    
    def _generate_siamese_explanation(self, similarity):
        if similarity > 85:
            return "Alta similitud detectada. Ambas redes extrajeron características similares."
        elif similarity > 70:
            return "Similitud moderada. Las redes encontraron algunas características comunes."
        else:
            return "Baja similitud. Las características extraídas son claramente diferentes."
    
    def demonstrate_deepface_facenet(self):
        """Provide educational demonstration of DeepFace and FaceNet"""
        return {
            'deepface': {
                'description': 'DeepFace utiliza una red neuronal profunda de 9 capas con 120 millones de parámetros.',
                'architecture': 'CNN con conectividad local, usando alineación 3D y aprendizaje métrico',
                'key_feature': 'Usa arquitectura tipo Siamese con pérdida contrastiva'
            },
            'facenet': {
                'description': 'FaceNet usa arquitectura Inception ResNet con pérdida tripleta.',
                'architecture': 'CNN profunda con módulos Inception, salida de 128 dimensiones',
                'key_feature': 'Usa función de pérdida tripleta que optimiza directamente'
            },
            'comparison': {
                'similarities': [
                    'Ambas usan arquitecturas CNN profundas',
                    'Ambas aprenden espacios de embedding',
                    'Ambas usan verificación basada en similitud'
                ],
                'differences': [
                    'DeepFace usa pérdida contrastiva, FaceNet usa pérdida tripleta',
                    'DeepFace tiene 120M parámetros, FaceNet es más eficiente',
                    'Diferentes arquitecturas (9 capas vs Inception)'
                ]
            }
        }

# ============================================================================
# TKINTER APPLICATION CLASS
# ============================================================================

class FaceRecognitionApp:
    """Main application class for the Face Recognition Educational App"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Educational App")
        self.root.geometry("1400x900")
        self.root.configure(bg=COLORS['bg'])
        
        # Initialize engine
        self.engine = SimulatedFaceEngine()
        
        # State variables
        self.current_image1 = None
        self.current_image2 = None
        self.current_image_path1 = None
        self.current_image_path2 = None
        self.demo_images = []
        self.current_demo_index = 0
        
        # Setup UI
        self._setup_styles()
        self._create_menu()
        self._create_main_layout()
        self._create_tabs()
        
        # Load demo images after UI is created
        self._load_demo_images()
        
    def _setup_styles(self):
        """Configure ttk styles"""
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=COLORS['bg'])
        style.configure('TNotebook.Tab', padding=[10, 5])
        style.configure('TFrame', background=COLORS['bg'])
        style.configure('TLabel', background=COLORS['bg'], foreground=COLORS['text'])
        style.configure('TLabelframe', background=COLORS['bg'])
        style.configure('TLabelframe.Label', background=COLORS['bg'])
        style.configure('Primary.TButton', 
                       background=COLORS['accent'],
                       foreground='white',
                       padding=[10, 5])
    
    def _create_menu(self):
        """Create application menu"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Archivo", menu=file_menu)
        file_menu.add_command(label="Cargar Imagen 1", command=lambda: self._load_image(1))
        file_menu.add_command(label="Cargar Imagen 2", command=lambda: self._load_image(2))
        file_menu.add_separator()
        file_menu.add_command(label="Cargar Demos", command=self._load_demo_images)
        file_menu.add_separator()
        file_menu.add_command(label="Salir", command=self.root.quit)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Ayuda", menu=help_menu)
        help_menu.add_command(label="Acerca de", command=self._show_about)
        help_menu.add_command(label="Documentación", command=self._show_documentation)
    
    def _create_main_layout(self):
        """Create main application layout"""
        self.main_container = ttk.Frame(self.root)
        self.main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self._create_header()
        
        self.content_frame = ttk.Frame(self.main_container)
        self.content_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        self._create_image_panel()
        self._create_info_panel()
    
    def _create_header(self):
        """Create application header"""
        header = ttk.Frame(self.main_container)
        header.pack(fill=tk.X, pady=(0, 10))
        
        title = ttk.Label(header, text="🧠 Face Recognition Educational App",
                         font=FONT_TITLE)
        title.pack(side=tk.LEFT)
        
        self.status_label = ttk.Label(header, text="Listo", font=FONT_SMALL)
        self.status_label.pack(side=tk.RIGHT)
    
    def _create_image_panel(self):
        """Create panel for displaying images"""
        image_frame = ttk.LabelFrame(self.content_frame, text="Panel de Imágenes", padding=10)
        image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.image_container = ttk.Frame(image_frame)
        self.image_container.pack(fill=tk.BOTH, expand=True)
        
        # Image 1
        self.image1_label = ttk.Label(self.image_container, text="Imagen 1 (Referencia)", 
                                      font=FONT_SUBTITLE)
        self.image1_label.grid(row=0, column=0, padx=5, pady=5)
        
        self.image1_display = tk.Label(self.image_container, bg='white', 
                                       width=300, height=300,
                                       relief=tk.RAISED, borderwidth=2)
        self.image1_display.grid(row=1, column=0, padx=5, pady=5)
        
        # Image 2
        self.image2_label = ttk.Label(self.image_container, text="Imagen 2 (Consulta)",
                                      font=FONT_SUBTITLE)
        self.image2_label.grid(row=0, column=1, padx=5, pady=5)
        
        self.image2_display = tk.Label(self.image_container, bg='white',
                                       width=300, height=300,
                                       relief=tk.RAISED, borderwidth=2)
        self.image2_display.grid(row=1, column=1, padx=5, pady=5)
        
        # Navigation buttons for demos
        nav_frame = ttk.Frame(self.image_container)
        nav_frame.grid(row=2, column=0, columnspan=2, pady=10)
        
        ttk.Button(nav_frame, text="◀ Anterior", 
                  command=self._prev_demo).pack(side=tk.LEFT, padx=5)
        ttk.Button(nav_frame, text="Siguiente ▶",
                  command=self._next_demo).pack(side=tk.LEFT, padx=5)
        
        # Image controls
        controls = ttk.Frame(self.image_container)
        controls.grid(row=3, column=0, columnspan=2, pady=10)
        
        ttk.Button(controls, text="Cargar Imagen 1", 
                  command=lambda: self._load_image(1),
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        ttk.Button(controls, text="Cargar Imagen 2",
                  command=lambda: self._load_image(2),
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        ttk.Button(controls, text="Cargar Demos",
                  command=self._load_demo_images,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
    
    def _create_info_panel(self):
        """Create panel for displaying results and explanations"""
        info_frame = ttk.LabelFrame(self.content_frame, text="Resultados y Explicaciones",
                                   padding=10)
        info_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        self.results_text = tk.Text(info_frame, height=15, width=45,
                                   font=FONT_NORMAL, wrap=tk.WORD)
        self.results_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.results_text.config(state=tk.DISABLED)
        
        self.progress = ttk.Progressbar(info_frame, length=200, mode='determinate')
        self.progress.pack(fill=tk.X, pady=5)
    
    def _create_tabs(self):
        """Create tabbed interface for different functionalities"""
        self.notebook = ttk.Notebook(self.main_container)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Tab 1: Face Verification
        self.verification_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.verification_tab, text="Verificación Facial")
        self._create_verification_tab()
        
        # Tab 2: One-Shot Learning
        self.one_shot_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.one_shot_tab, text="One-Shot Learning")
        self._create_one_shot_tab()
        
        # Tab 3: Siamese Networks
        self.siamese_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.siamese_tab, text="Redes Siamesas")
        self._create_siamese_tab()
        
        # Tab 4: DeepFace & FaceNet
        self.deep_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.deep_tab, text="DeepFace & FaceNet")
        self._create_deep_tab()
    
    def _create_verification_tab(self):
        """Create face verification tab content"""
        controls = ttk.Frame(self.verification_tab)
        controls.pack(fill=tk.X, pady=10)
        
        ttk.Label(controls, text="La verificación facial compara dos rostros para determinar si pertenecen a la misma persona.",
                 font=FONT_NORMAL).pack(pady=5)
        
        btn_frame = ttk.Frame(controls)
        btn_frame.pack(pady=10)
        
        ttk.Button(btn_frame, text="🔍 Verificar Rostros", 
                  command=self._perform_verification,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        ttk.Button(btn_frame, text="Explicar Proceso",
                  command=self._explain_verification,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        self.verification_results = tk.Text(self.verification_tab, height=12,
                                           font=FONT_NORMAL, wrap=tk.WORD)
        self.verification_results.pack(fill=tk.BOTH, expand=True, pady=10)
        self.verification_results.config(state=tk.DISABLED)
    
    def _create_one_shot_tab(self):
        """Create one-shot learning tab content"""
        controls = ttk.Frame(self.one_shot_tab)
        controls.pack(fill=tk.X, pady=10)
        
        ttk.Label(controls, text="One-Shot Learning reconoce una persona usando una sola imagen de referencia.",
                 font=FONT_NORMAL).pack(pady=5)
        
        ref_frame = ttk.LabelFrame(controls, text="Seleccionar Persona de Referencia", padding=5)
        ref_frame.pack(pady=5)
        
        self.ref_person_var = tk.StringVar()
        people = list(self.engine.face_db.keys())[:5]
        ref_dropdown = ttk.Combobox(ref_frame, textvariable=self.ref_person_var,
                                   values=people, state='readonly', width=20)
        ref_dropdown.pack(side=tk.LEFT, padx=5)
        if people:
            ref_dropdown.set(people[0])
        
        ttk.Button(ref_frame, text="Cargar Referencia",
                  command=self._load_reference_image).pack(side=tk.LEFT, padx=5)
        
        btn_frame = ttk.Frame(controls)
        btn_frame.pack(pady=10)
        
        ttk.Button(btn_frame, text="🎯 Identificar Persona",
                  command=self._perform_one_shot,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        ttk.Button(btn_frame, text="Explicar Concepto",
                  command=self._explain_one_shot,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        self.one_shot_results = tk.Text(self.one_shot_tab, height=12,
                                       font=FONT_NORMAL, wrap=tk.WORD)
        self.one_shot_results.pack(fill=tk.BOTH, expand=True, pady=10)
        self.one_shot_results.config(state=tk.DISABLED)
    
    def _create_siamese_tab(self):
        """Create Siamese networks tab content"""
        controls = ttk.Frame(self.siamese_tab)
        controls.pack(fill=tk.X, pady=10)
        
        ttk.Label(controls, text="Las redes siamesas usan redes gemelas para extraer y comparar características.",
                 font=FONT_NORMAL).pack(pady=5)
        
        btn_frame = ttk.Frame(controls)
        btn_frame.pack(pady=10)
        
        ttk.Button(btn_frame, text="🧠 Simular Red Siamesa",
                  command=self._simulate_siamese,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        ttk.Button(btn_frame, text="Mostrar Arquitectura",
                  command=self._show_siamese_architecture,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        # Create frame for results and visualization
        content_frame = ttk.Frame(self.siamese_tab)
        content_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Results text
        self.siamese_results = tk.Text(content_frame, height=8,
                                      font=FONT_NORMAL, wrap=tk.WORD)
        self.siamese_results.pack(fill=tk.BOTH, expand=True, side=tk.LEFT, padx=(0, 5))
        self.siamese_results.config(state=tk.DISABLED)
        
        # Matplotlib visualization
        fig_frame = ttk.Frame(content_frame)
        fig_frame.pack(fill=tk.BOTH, expand=True, side=tk.RIGHT)
        
        self.siamese_fig, (self.siamese_ax1, self.siamese_ax2) = plt.subplots(1, 2, figsize=(6, 3))
        self.siamese_canvas = FigureCanvasTkAgg(self.siamese_fig, master=fig_frame)
        self.siamese_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._update_siamese_visualization(None, None)
    
    def _create_deep_tab(self):
        """Create DeepFace and FaceNet tab content"""
        controls = ttk.Frame(self.deep_tab)
        controls.pack(fill=tk.X, pady=10)
        
        ttk.Label(controls, text="DeepFace y FaceNet son sistemas avanzados de reconocimiento facial.",
                 font=FONT_NORMAL).pack(pady=5)
        
        btn_frame = ttk.Frame(controls)
        btn_frame.pack(pady=10)
        
        ttk.Button(btn_frame, text="📊 Mostrar Comparación",
                  command=self._show_deep_comparison,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        ttk.Button(btn_frame, text="Explicar Principios",
                  command=self._explain_deep_principles,
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)
        
        self.deep_results = tk.Text(self.deep_tab, height=15,
                                   font=FONT_NORMAL, wrap=tk.WORD)
        self.deep_results.pack(fill=tk.BOTH, expand=True, pady=10)
        self.deep_results.config(state=tk.DISABLED)
    
    # ========================================================================
    # CORE FUNCTIONALITY METHODS
    # ========================================================================
    
    def _load_image(self, image_num):
        """Load an image from file"""
        filetypes = [("Image files", "*.png *.jpg *.jpeg *.gif *.bmp")]
        filename = filedialog.askopenfilename(title=f"Seleccionar Imagen {image_num}",
                                             filetypes=filetypes)
        if filename:
            self._display_image(filename, image_num)
            self.status_label.config(text=f"Imagen {image_num} cargada")
            self._clear_results()
    
    def _display_image(self, image_path, image_num):
        """Display an image in the appropriate label"""
        try:
            img = Image.open(image_path)
            img = img.resize((300, 300), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            if image_num == 1:
                self.image1_display.config(image=photo)
                self.image1_display.image = photo
                self.current_image_path1 = image_path
                self.current_image1 = img
            else:
                self.image2_display.config(image=photo)
                self.image2_display.image = photo
                self.current_image_path2 = image_path
                self.current_image2 = img
                
        except Exception as e:
            messagebox.showerror("Error", f"Error al cargar imagen: {str(e)}")
    
    def _load_demo_images(self):
        """Load demonstration images (simulated)"""
        self.demo_images = []
        people = list(self.engine.face_db.keys())[:8]
        
        for i, person in enumerate(people):
            size = (300, 300)
            img = Image.new('RGB', size, self._generate_face_color(i))
            draw = ImageDraw.Draw(img)
            
            # Draw face features
            draw.ellipse([50, 50, 250, 250], fill=self._generate_face_color(i+1), outline='black')
            draw.ellipse([100, 120, 130, 150], fill='white')
            draw.ellipse([170, 120, 200, 150], fill='white')
            draw.ellipse([110, 130, 120, 140], fill='black')
            draw.ellipse([180, 130, 190, 140], fill='black')
            draw.arc([120, 180, 180, 210], start=0, end=180, fill='red', width=2)
            draw.line([150, 150, 150, 170], fill='black', width=2)
            
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()
            draw.text((20, 270), f"{person}", fill='black', font=font)
            
            self.demo_images.append((person, img))
        
        if self.demo_images:
            self.current_demo_index = 0
            self._display_demo_image(self.current_demo_index)
            # Also load second image for verification demo
            if len(self.demo_images) > 1:
                self._display_demo_image_2(1)
            self.status_label.config(text=f"Demos cargadas: {len(self.demo_images)} imágenes")
            messagebox.showinfo("Éxito", f"Se cargaron {len(self.demo_images)} imágenes demo")
    
    def _generate_face_color(self, seed):
        """Generate consistent face color based on seed"""
        random.seed(seed)
        r = random.randint(180, 240)
        g = random.randint(150, 220)
        b = random.randint(130, 210)
        random.seed(None)
        return (r, g, b)
    
    def _display_demo_image(self, index):
        """Display a demo image in image1"""
        if index < len(self.demo_images):
            person, img = self.demo_images[index]
            photo = ImageTk.PhotoImage(img)
            self.image1_display.config(image=photo)
            self.image1_display.image = photo
            self.current_image1 = img
            self.status_label.config(text=f"Demo: {person}")
    
    def _display_demo_image_2(self, index):
        """Display a demo image in image2"""
        if index < len(self.demo_images):
            person, img = self.demo_images[index]
            photo = ImageTk.PhotoImage(img)
            self.image2_display.config(image=photo)
            self.image2_display.image = photo
            self.current_image2 = img
    
    def _prev_demo(self):
        """Show previous demo image"""
        if self.demo_images:
            self.current_demo_index = (self.current_demo_index - 1) % len(self.demo_images)
            self._display_demo_image(self.current_demo_index)
            # Also update image2 with next image
            next_idx = (self.current_demo_index + 1) % len(self.demo_images)
            self._display_demo_image_2(next_idx)
            self._clear_results()
    
    def _next_demo(self):
        """Show next demo image"""
        if self.demo_images:
            self.current_demo_index = (self.current_demo_index + 1) % len(self.demo_images)
            self._display_demo_image(self.current_demo_index)
            next_idx = (self.current_demo_index + 1) % len(self.demo_images)
            self._display_demo_image_2(next_idx)
            self._clear_results()
    
    def _clear_results(self):
        """Clear all result text areas"""
        for widget in [self.verification_results, self.one_shot_results, 
                      self.siamese_results, self.deep_results, self.results_text]:
            try:
                widget.config(state=tk.NORMAL)
                widget.delete(1.0, tk.END)
                widget.config(state=tk.DISABLED)
            except:
                pass
    
    def _display_general_results(self, text):
        """Display results in the general results area"""
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, text)
        self.results_text.config(state=tk.DISABLED)
    
    def _perform_verification(self):
        """Perform face verification on loaded images"""
        if not self.current_image1 or not self.current_image2:
            messagebox.showwarning("Advertencia", "¡Cargue dos imágenes primero!")
            return
        
        try:
            self._update_status("Realizando verificación facial...")
            self.progress['value'] = 30
            
            img1_data = self._image_to_data(self.current_image1)
            img2_data = self._image_to_data(self.current_image2)
            
            self.progress['value'] = 60
            result = self.engine.verify_faces(img1_data, img2_data)
            
            self.progress['value'] = 90
            self._display_verification_result(result)
            
            self.progress['value'] = 100
            self._update_status("Verificación completada")
            
        except Exception as e:
            messagebox.showerror("Error", f"Verificación falló: {str(e)}")
            self.progress['value'] = 0
    
    def _image_to_data(self, img):
        """Convert PIL Image to data for processing"""
        if img.mode != 'L':
            img = img.convert('L')
        img = img.resize((128, 128))
        return np.array(img).flatten()
    
    def _display_verification_result(self, result):
        """Display verification results"""
        text = "=" * 50 + "\n"
        text += "RESULTADOS DE VERIFICACIÓN FACIAL\n"
        text += "=" * 50 + "\n\n"
        
        status = "✅ MISMA PERSONA" if result['is_same'] else "❌ PERSONAS DIFERENTES"
        text += f"Resultado: {status}\n"
        text += f"Confianza: {result['confidence']:.1f}%\n"
        text += f"Similitud: {result['similarity']:.1f}%\n\n"
        
        text += "Explicación:\n"
        text += f"{result['explanation']}\n\n"
        
        text += "Detalles Técnicos:\n"
        text += "• Extracción de características: Embedding 128-dimensional\n"
        text += "• Métrica de similitud: Coseno\n"
        text += "• Umbral: 70% de similitud\n"
        
        self.verification_results.config(state=tk.NORMAL)
        self.verification_results.delete(1.0, tk.END)
        self.verification_results.insert(tk.END, text)
        self.verification_results.config(state=tk.DISABLED)
        self._display_general_results(text)
    
    def _explain_verification(self):
        """Display educational explanation"""
        text = """
        EXPLICACIÓN DE VERIFICACIÓN FACIAL
        
        La verificación facial es el proceso de determinar si dos imágenes 
        de rostros pertenecen a la misma persona.
        
        Proceso:
        1. Detección de rostros en las imágenes
        2. Extracción de características usando deep learning
        3. Generación de embeddings (vectores matemáticos)
        4. Cálculo de similitud usando métricas de distancia
        5. Decisión basada en umbral de similitud
        
        Conceptos Clave:
        • Embeddings: Representaciones matemáticas de rostros
        • Métricas de similitud: Coseno, distancia Euclidiana
        • Umbral: Límite para la decisión
        
        Aplicaciones:
        • Sistemas de seguridad
        • Verificación de identidad
        • Aplicaciones móviles
        """
        
        self.verification_results.config(state=tk.NORMAL)
        self.verification_results.delete(1.0, tk.END)
        self.verification_results.insert(tk.END, text)
        self.verification_results.config(state=tk.DISABLED)
        self._display_general_results(text)
    
    def _load_reference_image(self):
        """Load reference image for one-shot learning"""
        person = self.ref_person_var.get()
        if person:
            people = list(self.engine.face_db.keys())[:5]
            if person in people:
                index = people.index(person)
                self._display_demo_image(index)
                self.status_label.config(text=f"Referencia cargada: {person}")
                self._clear_results()
    
    def _perform_one_shot(self):
        """Perform one-shot learning identification"""
        if not self.current_image1:
            messagebox.showwarning("Advertencia", "¡Cargue una imagen de referencia primero!")
            return
        
        try:
            self._update_status("Realizando One-Shot Learning...")
            self.progress['value'] = 30
            
            ref_data = self._image_to_data(self.current_image1)
            query_data = ref_data
            
            self.progress['value'] = 60
            result = self.engine.one_shot_learning(ref_data, query_data)
            
            self.progress['value'] = 90
            self._display_one_shot_result(result)
            
            self.progress['value'] = 100
            self._update_status("One-Shot Learning completado")
            
        except Exception as e:
            messagebox.showerror("Error", f"One-Shot Learning falló: {str(e)}")
            self.progress['value'] = 0
    
    def _display_one_shot_result(self, result):
        """Display one-shot learning results"""
        text = "=" * 50 + "\n"
        text += "RESULTADOS DE ONE-SHOT LEARNING\n"
        text += "=" * 50 + "\n\n"
        
        text += f"🎯 Mejor coincidencia: {result['best_match']}\n"
        status = "✅ COINCIDENCIA ENCONTRADA" if result['is_match'] else "❌ SIN COINCIDENCIA CONFIABLE"
        text += f"Estado: {status}\n"
        text += f"Confianza: {result['confidence']:.1f}%\n\n"
        
        text += "Ranking de Similitud:\n"
        for i, rank in enumerate(result['rankings'][:5], 1):
            text += f"  {i}. {rank['person']}: {rank['average_similarity']:.1f}% "
            text += f"(muestras: {rank['sample_count']})\n"
        
        text += "\n" + f"Explicación:\n{result['explanation']}\n"
        
        self.one_shot_results.config(state=tk.NORMAL)
        self.one_shot_results.delete(1.0, tk.END)
        self.one_shot_results.insert(tk.END, text)
        self.one_shot_results.config(state=tk.DISABLED)
        self._display_general_results(text)
    
    def _explain_one_shot(self):
        """Display educational explanation of one-shot learning"""
        text = """
        EXPLICACIÓN DE ONE-SHOT LEARNING
        
        One-shot learning es la capacidad de reconocer a una persona 
        usando solo una imagen de referencia.
        
        Conceptos Clave:
        • Few-shot learning: Aprendizaje con ejemplos limitados
        • Transfer learning: Uso de modelos pre-entrenados
        • Metric learning: Aprendizaje de funciones de similitud
        
        Cómo funciona:
        1. Extrae características de la imagen de referencia
        2. Compara con una base de datos de rostros conocidos
        3. Encuentra la coincidencia más similar
        4. Decide si la similitud supera el umbral
        
        Ventajas:
        • Requiere datos mínimos de entrenamiento
        • Rápida adaptación a nuevas identidades
        • Ideal para verificación de identidad
        
        Desafíos:
        • Sensibilidad a variaciones (pose, iluminación)
        • Riesgo de falsas coincidencias
        • Requiere extracción de características de alta calidad
        """
        
        self.one_shot_results.config(state=tk.NORMAL)
        self.one_shot_results.delete(1.0, tk.END)
        self.one_shot_results.insert(tk.END, text)
        self.one_shot_results.config(state=tk.DISABLED)
        self._display_general_results(text)
    
    def _simulate_siamese(self):
        """Simulate Siamese network processing"""
        if not self.current_image1 or not self.current_image2:
            messagebox.showwarning("Advertencia", "¡Cargue dos imágenes primero!")
            return
        
        try:
            self._update_status("Simulando red siamesa...")
            self.progress['value'] = 30
            
            img1_data = self._image_to_data(self.current_image1)
            img2_data = self._image_to_data(self.current_image2)
            
            self.progress['value'] = 60
            result = self.engine.simulate_siamese_network(img1_data, img2_data)
            
            self.progress['value'] = 90
            self._update_siamese_visualization(result['feature_maps'][0],
                                              result['feature_maps'][1])
            self._display_siamese_result(result)
            
            self.progress['value'] = 100
            self._update_status("Simulación completada")
            
        except Exception as e:
            messagebox.showerror("Error", f"Simulación falló: {str(e)}")
            self.progress['value'] = 0
    
    def _update_siamese_visualization(self, features1, features2):
        """Update Siamese network visualization"""
        self.siamese_ax1.clear()
        self.siamese_ax2.clear()
        
        if features1 is not None and features2 is not None:
            self.siamese_ax1.imshow(features1[0], cmap='gray', aspect='auto')
            self.siamese_ax1.set_title('Red 1 - Mapa de Características')
            self.siamese_ax1.axis('off')
            
            self.siamese_ax2.imshow(features2[0], cmap='gray', aspect='auto')
            self.siamese_ax2.set_title('Red 2 - Mapa de Características')
            self.siamese_ax2.axis('off')
        else:
            self.siamese_ax1.text(0.5, 0.5, 'Cargue rostros y ejecute\nla simulación para ver\nlos mapas de características',
                                 ha='center', va='center', transform=self.siamese_ax1.transAxes)
            self.siamese_ax1.axis('off')
            self.siamese_ax2.text(0.5, 0.5, 'Las redes siamesas\ncomparan características\nentre dos imágenes',
                                 ha='center', va='center', transform=self.siamese_ax2.transAxes)
            self.siamese_ax2.axis('off')
        
        self.siamese_fig.tight_layout()
        self.siamese_canvas.draw()
    
    def _display_siamese_result(self, result):
        """Display Siamese network results"""
        text = "=" * 50 + "\n"
        text += "SIMULACIÓN DE RED SIAMESA\n"
        text += "=" * 50 + "\n\n"
        
        status = "✅ MISMA IDENTIDAD" if result['is_same'] else "❌ IDENTIDADES DIFERENTES"
        text += f"Resultado: {status}\n"
        text += f"Similitud: {result['similarity']:.1f}%\n\n"
        
        text += "Arquitectura:\n"
        text += "• Redes gemelas comparten pesos\n"
        text += "• Capas convolucionales extraen características\n"
        text += "• Capa de embedding produce representación compacta\n"
        text += "• Métrica de distancia compara embeddings\n\n"
        
        text += f"Explicación:\n{result['explanation']}\n"
        
        self.siamese_results.config(state=tk.NORMAL)
        self.siamese_results.delete(1.0, tk.END)
        self.siamese_results.insert(tk.END, text)
        self.siamese_results.config(state=tk.DISABLED)
        self._display_general_results(text)
    
    def _show_siamese_architecture(self):
        """Display Siamese network architecture diagram"""
        text = """
        ARQUITECTURA DE RED SIAMESA
        
        Estructura:
        ┌─────────────────────────────────────────────────────┐
        │  Entrada 1 → [CNN] → [FC] → Embedding 1           │
        │                      ↓                            │
        │  Entrada 2 → [CNN] → [FC] → Embedding 2           │
        │                      ↓                            │
        │              Función de Similitud                  │
        │              (Coseno/Euclidiana)                   │
        │                      ↓                            │
        │                  Decisión                         │
        └─────────────────────────────────────────────────────┘
        
        Componentes Clave:
        1. Redes Gemelas: Dos redes idénticas que comparten pesos
        2. Extracción de Características: Capas CNN
        3. Capa de Embedding: Vector compacto de 128 dimensiones
        4. Función de Similitud: Compara los embeddings
        5. Capa de Decisión: Determina si hay coincidencia
        
        Ventajas:
        • Pesos compartidos aseguran extracción consistente
        • Aprende a maximizar similitud para la misma persona
        • Aprende a minimizar similitud para diferentes personas
        • Puede verificar rostros con datos limitados
        """
        
        self.siamese_results.config(state=tk.NORMAL)
        self.siamese_results.delete(1.0, tk.END)
        self.siamese_results.insert(tk.END, text)
        self.siamese_results.config(state=tk.DISABLED)
        self._display_general_results(text)
    
    def _show_deep_comparison(self):
        """Show comparison between DeepFace and FaceNet"""
        result = self.engine.demonstrate_deepface_facenet()
        
        text = "=" * 60 + "\n"
        text += "COMPARACIÓN: DEEPFACE VS FACENET\n"
        text += "=" * 60 + "\n\n"
        
        text += "DEEPFACE\n"
        text += "-" * 40 + "\n"
        text += f"Descripción: {result['deepface']['description']}\n"
        text += f"Arquitectura: {result['deepface']['architecture']}\n"
        text += f"Característica clave: {result['deepface']['key_feature']}\n\n"
        
        text += "FACENET\n"
        text += "-" * 40 + "\n"
        text += f"Descripción: {result['facenet']['description']}\n"
        text += f"Arquitectura: {result['facenet']['architecture']}\n"
        text += f"Característica clave: {result['facenet']['key_feature']}\n\n"
        
        text += "COMPARACIÓN\n"
        text += "-" * 40 + "\n"
        
        text += "Similitudes:\n"
        for sim in result['comparison']['similarities']:
            text += f"  • {sim}\n"
        
        text += "\nDiferencias:\n"
        for diff in result['comparison']['differences']:
            text += f"  • {diff}\n"
        
        text += "\n" + "=" * 60 + "\n"
        text += "Ambos sistemas demuestran que el reconocimiento facial\n"
        text += "es un problema resuelto con deep learning moderno.\n"
        
        self.deep_results.config(state=tk.NORMAL)
        self.deep_results.delete(1.0, tk.END)
        self.deep_results.insert(tk.END, text)
        self.deep_results.config(state=tk.DISABLED)
        self._display_general_results(text)
    
    def _explain_deep_principles(self):
        """Explain the principles behind DeepFace and FaceNet"""
        text = """
        DEEP LEARNING EN RECONOCIMIENTO FACIAL
        
        Por qué DeepFace y FaceNet usan principios similares:
        
        1. Arquitectura Compartida:
           • Usan redes neuronales profundas para extraer características
           • Extracción consistente en diferentes rostros
           
        2. Aprendizaje de Embeddings:
           • Convierten rostros a vectores (embeddings)
           • Capturan características distintivas
           • Rostros similares tienen embeddings similares
           
        3. Aprendizaje Métrico:
           • Aprenden una métrica de distancia para comparación
           • Minimizan distancia para la misma identidad
           • Maximizan distancia para diferentes identidades
           
        4. Funciones de Pérdida:
           • DeepFace: Pérdida contrastiva para verificación
           • FaceNet: Pérdida tripleta para aprendizaje directo
        
        Desafíos Actuales:
        • Variaciones de pose e iluminación
        • Oclusión (mascarillas, gafas)
        • Progresión de edad
        • Sesgos étnicos y demográficos
        • Preocupaciones de privacidad
        
        Impacto de los Sesgos:
        • Los sesgos del algoritmo reflejan sesgos en datos de entrenamiento
        • Algunos demográficos pueden tener menor precisión
        • Necesidad de datasets diversos y representativos
        • Equidad es crucial para aplicaciones reales
        """
        
        self.deep_results.config(state=tk.NORMAL)
        self.deep_results.delete(1.0, tk.END)
        self.deep_results.insert(tk.END, text)
        self.deep_results.config(state=tk.DISABLED)
        self._display_general_results(text)
    
    def _update_status(self, message):
        """Update status label with message"""
        self.status_label.config(text=message)
        self.root.update_idletasks()
    
    def _show_about(self):
        """Show about dialog"""
        about_text = """
        Face Recognition Educational App
        
        Versión: 2.0
        Autor: Educational Software Solutions
        
        Esta aplicación demuestra conceptos clave en reconocimiento facial:
        • Verificación Facial
        • One-Shot Learning
        • Redes Siamesas
        • DeepFace & FaceNet
        
        Para fines educativos.
        """
        messagebox.showinfo("Acerca de", about_text)
    
    def _show_documentation(self):
        """Show documentation"""
        doc_text = """
        APLICACIÓN EDUCATIVA DE RECONOCIMIENTO FACIAL
        ===============================================
        
        PROPÓSITO:
        Esta aplicación demuestra conceptos fundamentales en reconocimiento facial
        usando operaciones de deep learning simuladas.
        
        RELACIÓN ENTRE CONCEPTOS:
        • Verificación Facial: Tarea principal de comparar rostros
        • Redes Siamesas: Arquitectura para verificación facial
        • One-Shot Learning: Extensión usando referencia única
        • DeepFace/FaceNet: Implementaciones avanzadas
        
        GUÍA RÁPIDA:
        1. Cargue imágenes o use las demos
        2. Navegue por las pestañas para diferentes funcionalidades
        3. Haga clic en los botones para ejecutar operaciones
        4. Lea las explicaciones para entender los conceptos
        
        CARACTERÍSTICAS PRINCIPALES:
        • Explicaciones educativas para cada concepto
        • Demostraciones visuales de algoritmos
        • Operaciones de deep learning simuladas
        • Comparaciones interactivas
        
        NOTAS TÉCNICAS:
        • Todas las operaciones son simuladas
        • Diseñado para propósitos educativos
        • Usa embeddings aleatorios para demostración
        """
        
        messagebox.showinfo("Documentación", doc_text)

# ============================================================================
# APPLICATION LAUNCH
# ============================================================================

def main():
    """Main function to launch the application"""
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()

if __name__ == "__main__":
    main()