import io
import os
from PIL import Image
from flask import Flask, redirect, render_template, request, send_from_directory, url_for
from flask_bootstrap import Bootstrap
from flask_wtf import FlaskForm
import torch
from torchvision import transforms
from utils.models import Decoder, VGGEncoder
from utils.utils import adaptive_instance_normalization, calc_mean_std
from werkzeug.utils import secure_filename
from wtforms import FileField, FloatField, HiddenField, SubmitField
from wtforms.validators import InputRequired

app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
Bootstrap(app)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


class UploadForm(FlaskForm):
    content = FileField('Content Image')
    style = FileField('Style Image')
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField('Alpha', default=1.0)
    submit = SubmitField('Transfer Style')


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
encoder = VGGEncoder('vgg_normalised.pth').to(device)
decoder = Decoder().to(device)

# Added map_location=device so it loads cleanly even on CPU
decoder.load_state_dict(
    torch.load(
        r'C:\Users\Asus\OneDrive\Desktop\major_project 2\decoder_epoch_5.pth',
        map_location=device,
    )
)
encoder.eval()
decoder.eval()


def allowed_file(filename):
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower()
        in app.config['ALLOWED_EXTENSIONS']
    )


def style_transfer(
    content_image, style_image, encoder, decoder, alpha, device
):
    content_transform = transforms.Compose(
        [transforms.Resize(512), transforms.ToTensor()]
    )
    style_transform = transforms.Compose(
        [transforms.Resize(512), transforms.ToTensor()]
    )

    content_tensor = content_transform(content_image).unsqueeze(0).to(device)
    style_tensor = style_transform(style_image).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats = encoder(content_tensor, is_test=True)
        style_feats = encoder(style_tensor, is_test=True)
        stylized_feats = adaptive_instance_normalization(
            content_feats, style_feats
        )
        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats
        stylized_image = decoder(stylized_feats)

    return stylized_image


def save_image(image, path):
    image = image.cpu().clone()
    image = image.squeeze(0)
    image = image.clamp(0, 1)
    pil_image = transforms.ToPILImage()(image)
    pil_image.save(path)


@app.route('/', methods=['GET', 'POST'])
def index():
    form = UploadForm()
    result_image = None
    content_filename = None
    style_filename = None
    error = None

    if form.validate_on_submit():
        # Handle Content Image
        if form.content.data and form.content.data.filename:
            if allowed_file(form.content.data.filename):
                content_filename = secure_filename(form.content.data.filename)
                save_path = os.path.join(
                    app.config['UPLOAD_FOLDER'], content_filename
                )
                form.content.data.save(save_path)
                form.content_path.data = content_filename
        else:
            content_filename = form.content_path.data

        # Handle Style Image
        if form.style.data and form.style.data.filename:
            if allowed_file(form.style.data.filename):
                style_filename = secure_filename(form.style.data.filename)
                save_path = os.path.join(
                    app.config['UPLOAD_FOLDER'], style_filename
                )
                form.style.data.save(save_path)
                form.style_path.data = style_filename
        else:
            style_filename = form.style_path.data

        # Run Style Transfer
        if content_filename and style_filename:
            content_path = os.path.join(
                app.config['UPLOAD_FOLDER'], content_filename
            )
            style_path = os.path.join(
                app.config['UPLOAD_FOLDER'], style_filename
            )
            try:
                content_image = Image.open(content_path).convert('RGB')
                style_image = Image.open(style_path).convert('RGB')
                alpha = float(form.alpha.data)
                stylized_image = style_transfer(
                    content_image, style_image, encoder, decoder, alpha, device
                )
                result_filename = 'stylized_' + content_filename
                result_path = os.path.join(
                    app.config['UPLOAD_FOLDER'], result_filename
                )
                save_image(stylized_image, result_path)
                result_image = result_filename
            except Exception as e:
                error = str(e)
        else:
            if not content_filename:
                error = 'Please upload a content image.'
            elif not style_filename:
                error = 'Please upload a style image.'

    return render_template(
        'index.html',
        form=form,
        result_image=result_image,
        content_image=content_filename,
        style_image=style_filename,
        error=error,
    )


@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory('examples', filename)


if __name__ == '__main__':
    from werkzeug.serving import run_simple

    run_simple('localhost', 5000, app, use_reloader=True, use_debugger=True)
