from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    # Production RAG workspace: chat over the 20K-passage corpus or your own uploads, plus the metrics dashboard.
    path('', include('rag.urls')),
    # Original single-PDF chat with per-user provider/embedding/chunking settings.
    path('legacy/', include('chat.urls')),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
